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
#ifndef HYBRID_REGION_ENCODE_TENSOR_SPIKES
#define HYBRID_REGION_ENCODE_TENSOR_SPIKES 2
#endif
#ifndef HYBRID_REGION_ASSERT_ENCODED_RESET
#define HYBRID_REGION_ASSERT_ENCODED_RESET 0
#endif
#ifndef HYBRID_REGION_VECTOR_EDGE_LOAD
#define HYBRID_REGION_VECTOR_EDGE_LOAD 0
#endif
#ifndef HYBRID_REGION_SINGLETON_TWO_ROWS
#define HYBRID_REGION_SINGLETON_TWO_ROWS 0
#endif
#ifndef HYBRID_REGION_PHASE_BY_REGION
#define HYBRID_REGION_PHASE_BY_REGION 0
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
constexpr unsigned relay_mailbox_words = max_regions_per_block + region_graph::roi_count + block_warps;
constexpr int portal_lanes = region_graph::matched_portal_lanes;
constexpr bool clique = region_graph::matched_local_portal_clique;
constexpr int tensor_fanin = region_graph::matched_tensor_fanin;
constexpr int shared_edges = HYBRID_REGION_SHARED_EDGE_WORDS;
constexpr int shared_tensor = HYBRID_REGION_SHARED_TENSOR_WORDS;
constexpr bool shared_tensor_bias = HYBRID_REGION_SHARED_TENSOR_BIAS != 0;
constexpr bool vector_edge_load = HYBRID_REGION_VECTOR_EDGE_LOAD != 0;
constexpr bool singleton_two_rows = HYBRID_REGION_SINGLETON_TWO_ROWS != 0;
constexpr bool phase_by_region = HYBRID_REGION_PHASE_BY_REGION != 0;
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
static_assert(!vector_edge_load || (inputs == 2 && shared_edges % inputs == 0));
static_assert(early_tiles >= 0 && early_tiles <= tiles);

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

constexpr int tensor_state_encoding = HYBRID_REGION_ENCODE_TENSOR_SPIKES;
static_assert(tensor_state_encoding >= 0 && tensor_state_encoding <= 2);

__device__ __forceinline__ unsigned nonzero_half_words(unsigned bits) {
    return ((bits & 0x0000ffffu) ? 0x0000ffffu : 0)
         | ((bits & 0xffff0000u) ? 0xffff0000u : 0);
}

__device__ __forceinline__ __half2 decode_tensor_voltage(__half2 state, __half2 one) {
    using namespace fast_warp;
    const unsigned bits = pack_half2(state);
    const unsigned fired = __hge2_mask(state, one);
    const unsigned voltage = bits & ~fired;
    if constexpr (tensor_state_encoding == 2) {
        // Finite fired state has marker +1. Values >= +2 encode a fired
        // NaN's sign and payload, preserving the original reset FMA bits.
        const unsigned special = (bits ^ pack_half2(one)) & fired;
        if (special != 0) {
            const unsigned payload = (bits & 0x03ff03ffu) | ((bits & 0x04000400u) << 5);
            return unpack_half2(voltage | ((0x7c007c00u | payload) & nonzero_half_words(special)));
        }
    }
    return unpack_half2(voltage);
}

__device__ __forceinline__ __half2 encode_tensor_voltage(__half2 voltage, __half2 fired) {
    using namespace fast_warp;
    const unsigned reset = pack_half2(voltage);
    const unsigned spike = pack_half2(fired);
    if constexpr (tensor_state_encoding == 2 || HYBRID_REGION_ASSERT_ENCODED_RESET) {
        const unsigned firing_lanes = nonzero_half_words(spike);
        const unsigned special = reset & firing_lanes;
        if (special != 0) {
            if constexpr (tensor_state_encoding == 2) {
                const unsigned special_lanes = nonzero_half_words(special);
                const unsigned payload = (special & 0x03ff03ffu) | ((special & 0x80008000u) >> 5);
                return unpack_half2(((reset | spike) & ~special_lanes)
                                  | ((0x40004000u | payload) & special_lanes));
            } else {
                asm volatile("trap;");
            }
        }
    }
    // A finite firing voltage v >= 1 produces exactly +0 from fma(-v, 1, v).
    // A non-firing reset is stored verbatim, including any NaN.
    return unpack_half2(reset | spike);
}

// Each warp is a self-contained LIF loop. Its regions share the warp's lanes,
// while each region's Tensor ring stays inside it.
template<int Regions, bool Trace, bool SecondRow, bool Relay>
__device__ __forceinline__ void update(const float* weights, const uint32_t* plan,
                                      uint32_t* global_boxes, float* out_v, uint32_t* out_spikes,
                                      unsigned ticks, int period, uint32_t* final_current,
                                      unsigned* shared) {
    using namespace fast_warp;
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = Relay ? blockIdx.x * block_warps + threadIdx.x / 32
                                : (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const float* slab = weights + size_t(warp) * weight_stride;
    const float* tensor_bias = slab + tiles * 256;
    const float* cuda_weights = tensor_bias + tensor_cells;
    const float* cuda_bias = cuda_weights + groups * inputs * 32;
    const float* return_weights = cuda_bias + groups * 32;
    const unsigned first_roi = plan[1];
    const unsigned first_slot = first_roi - plan[2];
    const unsigned route_a = plan[4 + lane];
    const unsigned route_b = SecondRow ? plan[36 + lane] : 0;
    const unsigned multiplier_a = route_a & route_multiplier_mask;
    const unsigned multiplier_b = route_b & route_multiplier_mask;
    const unsigned publish_routes = plan[0] >> 8;
    const unsigned* const inboxes = shared + shared_parameter_words;
    auto* const mailboxes = shared + shared_parameter_words;
    const unsigned mirror_a = Relay ? mirror_address(route_a, inboxes) : 0;
    const unsigned mirror_b = Relay && SecondRow ? mirror_address(route_b, inboxes) : 0;
    volatile unsigned* const cache = shared + threadIdx.x;
    auto* const edge_cache = shared + tiles * shared_tile_words * block_threads;
    RowWeights rows[tiles];
    [[maybe_unused]] SpikeTile bias[tiles];
    [[maybe_unused]] SpikeTile spikes[tensor_state_encoding == 0 ? tiles : 1] = {};
    __half2 voltage[tiles][2] = {};
    __half2 extra_w[pairs][inputs], extra_bias[pairs], extra_return[pairs];
    __half2 extra_v[pairs] = {}, extra_spikes[pairs] = {};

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
        } else if constexpr (Relay && shared_tensor == 2) {
            const unsigned address = static_cast<unsigned>(
                __cvta_generic_to_shared(shared + 2 * (m * block_threads + threadIdx.x)));
            asm volatile("st.shared.v2.u32 [%0],{%1,%2};" :: "r"(address),
                         "r"(rows[m].a[0]), "r"(rows[m].a[1]) : "memory");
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
            if (g * inputs + e < shared_edges) {
                if constexpr (vector_edge_load)
                    edge_cache[(g * block_threads + threadIdx.x) * inputs + e] = pack_half2(weight);
                else
                    cache[(tiles * shared_tile_words + g * inputs + e) * block_threads] = pack_half2(weight);
            } else {
                extra_w[g][e] = weight;
            }
        }
        extra_bias[g] = extra_weights<groups>(cuda_bias + 64 * g + lane, 2 * g, 32);
        extra_return[g] = extra_weights<groups>(return_weights + 64 * g + lane, 2 * g, 32);
    }

    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);
    const __half2 one = __float2half2_rn(1.f);
    const auto spike_pair = [&](int tile, int pair) {
        if constexpr (tensor_state_encoding == 0)
            return spikes[tile].b[pair];
        else
            return pack_half2(__hge2(voltage[tile][pair], one));
    };
    const auto spike_tile = [&](int tile) -> SpikeTile {
        return {{spike_pair(tile, 0), spike_pair(tile, 1)}};
    };
    const auto previous_voltage = [&](int tile, int pair) {
        if constexpr (tensor_state_encoding == 0)
            return voltage[tile][pair];
        else
            return decode_tensor_voltage(voltage[tile][pair], one);
    };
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
                    lane < portal_lanes && (pack_half2(extra_spikes[pair]) & 0xffffu) != 0);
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
            } else if constexpr (Relay && shared_tensor == 2) {
                w = rows[tile];
                const unsigned address = static_cast<unsigned>(
                    __cvta_generic_to_shared(shared + 2 * (tile * block_threads + threadIdx.x)));
                asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                             : "=r"(w.a[0]), "=r"(w.a[1]) : "r"(address) : "memory");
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
            warmed[m] = recurrence(m, spike_tile(next_tile<Regions>(m)));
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
        __half2 old_extra[pairs];
        const auto update_cuda = [&](int g, int region) {
            const int slot = tensor_slot<Regions>(g);
            __half2 sum = __hadd2(extra_bias[g], current[region]);
            if constexpr (clique) {
                if (g == (pairs / Regions) * region && lane < portal_lanes) {
                    const unsigned count = __popc(my_mask[region]) - ((my_mask[region] >> lane) & 1u);
                    sum = __halves2half2(__hadd(__low2half(sum), __float2half_rn(float(count) * scale)),
                                        __high2half(sum));
                }
            }
            __half2 local_weight[inputs];
            if constexpr (vector_edge_load) {
                if (g * inputs < shared_edges) {
                    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                        edge_cache + (g * block_threads + threadIdx.x) * inputs));
                    unsigned w0, w1;
                    asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                 : "=r"(w0), "=r"(w1) : "r"(address) : "memory");
                    local_weight[0] = unpack_half2(w0);
                    local_weight[1] = unpack_half2(w1);
                }
            }
            #pragma unroll
            for (int e = 0; e < inputs; ++e) {
                const int source = e == 0 ? slot / 2 : next_tile<Regions>(slot / 2);
                __half2 weight;
                if (g * inputs + e < shared_edges) {
                    if constexpr (vector_edge_load)
                        weight = local_weight[e];
                    else
                        weight = unpack_half2(cache[(tiles * shared_tile_words + g * inputs + e) * block_threads]);
                } else {
                    weight = extra_w[g][e];
                }
                sum = __hfma2(weight, unpack_half2(spike_pair(source, slot % 2)), sum);
            }
            old_extra[g] = extra_spikes[g];
            const __half2 v = __hfma2(leak, extra_v[g], sum);
            const unsigned fired = __hge2_mask(v, one);
            extra_v[g] = unpack_half2(pack_half2(v) & ~fired);
            extra_spikes[g] = unpack_half2(pack_half2(one) & fired);
        };
        if constexpr (!phase_by_region) {
            #pragma unroll
            for (int g = 0; g < pairs; ++g) update_cuda(g, pair_region<Regions>(g));
        }
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            if constexpr (phase_by_region) {
                // These CUDA inputs, Tensor-ring edges, and returns stay within
                // one region. Retire its old spikes before computing the next.
                #pragma unroll
                for (int g = 0; g < pairs; ++g)
                    if (pair_region<Regions>(g) == region) update_cuda(g, region);
            }
            constexpr int span = tiles / Regions;
            // Only the last tile needs a copy of its source from before this tick.
            const SpikeTile first = spike_tile(region * span);
            #pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const int tile = region * span + offset;
                SpikeTile drive = tile < early_tiles ? warmed[tile] :
                    recurrence(tile, offset + 1 == span ? first : spike_tile(tile + 1));
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const int slot = tensor_slot<Regions>(g);
                    if (slot / 2 == tile) {
                        const __half2 dst = unpack_half2(drive.b[slot % 2]);
                        drive.b[slot % 2] = pack_half2(__hfma2(extra_return[g], old_extra[g], dst));
                    }
                }
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);
                    const __half2 v = __hfma2(leak, previous_voltage(tile, p), input);
                    const __half2 fired = __hge2(v, one);
                    const __half2 reset = __hfma2(__hneg2(v), fired, v);
                    if constexpr (tensor_state_encoding != 0)
                        voltage[tile][p] = encode_tensor_voltage(reset, fired);
                    else {
                        voltage[tile][p] = reset;
                        spikes[tile].b[p] = pack_half2(fired);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const size_t index = size_t(warp) * cells + 128 * m + 64 * p + lane;
            const __half2 spike = unpack_half2(spike_pair(m, p));
            out_v[index] = __half2float(__low2half(previous_voltage(m, p)));
            out_v[index + 32] = __half2float(__high2half(previous_voltage(m, p)));
            out_spikes[index] = __half2float(__low2half(spike)) != 0;
            out_spikes[index + 32] = __half2float(__high2half(spike)) != 0;
        }
    }
    #pragma unroll
    for (int g = 0; g < pairs; ++g) {
        const size_t index = size_t(warp) * cells + tensor_cells + 64 * g + lane;
        out_v[index] = __half2float(__low2half(extra_v[g]));
        out_v[index + 32] = __half2float(__high2half(extra_v[g]));
        out_spikes[index] = __half2float(__low2half(extra_spikes[g])) != 0;
        out_spikes[index + 32] = __half2float(__high2half(extra_spikes[g])) != 0;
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
    const bool second_row = plan[3] == 2;
    const unsigned regions = plan[0] & 0xffu;
    if (region_graph::desktop_layout && regions == 1) {
        if constexpr (singleton_two_rows) {
            if (second_row)
                update<1,Trace,true,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
            else
                update<1,Trace,false,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
        } else {
            update<1,Trace,false,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
        }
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
