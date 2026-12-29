#pragma once

#include "hybrid_cta_layout.hpp"
#include "region_graph.hpp"

#ifndef HYBRID_REGION_RELAY_IDLE_NS
#define HYBRID_REGION_RELAY_IDLE_NS 0
#endif
#ifndef HYBRID_REGION_RELAY_FORWARD_OUTPUT
#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 0
#endif
#ifndef HYBRID_REGION_AGGREGATE_REMOTE
#define HYBRID_REGION_AGGREGATE_REMOTE 0
#endif
#ifndef HYBRID_REGION_MAILBOX_STRIDE_WORDS
#define HYBRID_REGION_MAILBOX_STRIDE_WORDS (HYBRID_REGION_COMPUTE_WARPS == 11 ? 1 : HYBRID_CTA_MAILBOX_STRIDE_WORDS)
#endif

namespace region_snn {

static_assert(HYBRID_REGION_MAILBOX_STRIDE_WORDS > 0);
template<bool Relay>
__host__ __device__ constexpr std::size_t mailbox_word_offset(std::size_t roi) {
    return roi * (Relay ? HYBRID_REGION_MAILBOX_STRIDE_WORDS : hybrid_cta::stride_words);
}

namespace relay_detail {

constexpr unsigned lanes = 32;
constexpr unsigned full_warp = 0xffffffffu;
constexpr unsigned empty_source = 0xffffffffu;
constexpr unsigned cached_rows = 4;
constexpr unsigned source_capacity = cached_rows * lanes;
constexpr unsigned compute_warps = region_graph::compute_warps_per_block;
constexpr bool forward_output = HYBRID_REGION_RELAY_FORWARD_OUTPUT != 0;
constexpr bool aggregate_remote = HYBRID_REGION_AGGREGATE_REMOTE != 0;
constexpr unsigned current_bits = 10;
constexpr unsigned packed_source_words = 8;
constexpr unsigned sources_per_word = 4;
constexpr unsigned empty_index = source_capacity;
constexpr unsigned aggregate_plan_head = 1 + lanes;
constexpr unsigned aggregate_plan_words = aggregate_plan_head + packed_source_words * lanes;
constexpr unsigned aggregate_inputs = source_capacity + 1;
constexpr unsigned aggregate_inbox_words = aggregate_inputs + compute_warps;
static_assert(compute_warps < lanes);
static_assert(region_graph::max_regions_per_block <= lanes);
static_assert(empty_index < 256);

__device__ __forceinline__ bool finished(const uint32_t* done, unsigned lane) {
    unsigned value = 1;
    if (lane < compute_warps) {
        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(done + lane));
        asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];"
                     : "=r"(value) : "r"(address) : "memory");
    }
    return __all_sync(full_warp, value != 0);
}

__device__ __forceinline__ unsigned receive(const uint32_t* boxes, unsigned source) {
    // Padding lanes read a valid slot and skip the mirror store.
    const unsigned slot = source == empty_source ? 0 : source;
    unsigned value;
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];"
                 : "=r"(value) : "l"(boxes + mailbox_word_offset<true>(slot)) : "memory");
    return value;
}

__device__ __forceinline__ void publish(uint32_t* mirrors, unsigned source, unsigned value) {
    if (source != empty_source) {
        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(mirrors + source));
        asm volatile("st.relaxed.cta.shared.u32 [%0],%1;"
                     :: "r"(address), "r"(value) : "memory");
    }
}

__device__ __forceinline__ void store_word(uint32_t* address, unsigned value) {
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(address));
    asm volatile("st.relaxed.cta.shared.u32 [%0],%1;" :: "r"(shared), "r"(value) : "memory");
}

__device__ __forceinline__ unsigned load_word(const uint32_t* address) {
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(address));
    unsigned value;
    asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];" : "=r"(value) : "r"(shared) : "memory");
    return value;
}

__device__ __forceinline__ unsigned load_lane_zero(const uint32_t* address, unsigned lane) {
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(address));
    unsigned value = 0;
    asm volatile("{ .reg .pred first; setp.eq.u32 first,%2,0;"
                 "@first ld.relaxed.cta.shared.u32 %0,[%1]; }"
                 : "+r"(value) : "r"(shared), "r"(lane) : "memory");
    return value;
}

} // namespace relay_detail

template<bool Relay>
__device__ __forceinline__ void publish_global(uint32_t* boxes, unsigned roi, unsigned mask) {
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::
                 "l"(boxes + mailbox_word_offset<Relay>(roi)), "r"(mask) : "memory");
}

// A dedicated warp repeatedly mirrors one complete list of remote sources.
// Only this warp consumes global loads. Compute warps may use any mirror value.
__device__ __forceinline__ void relay(const uint32_t* source_ids, unsigned source_count,
                                      uint32_t* global_boxes, uint32_t* mirrors,
                                      uint32_t* done, uint32_t* rounds_out,
                                      const uint32_t* local_boxes, unsigned first_roi, unsigned roi_count) {
    using namespace relay_detail;
    const unsigned lane = threadIdx.x & (lanes - 1);
    const unsigned rows = source_count / lanes;
    unsigned rounds = 0;
    unsigned sources[cached_rows];
    unsigned degree_words = 0, destination = 0;
    unsigned fan_in[packed_source_words];
    if constexpr (aggregate_remote) {
        const auto* const aggregate = source_ids + source_capacity;
        degree_words = aggregate[0];
        destination = aggregate[1 + lane];
        #pragma unroll
        for (unsigned word = 0; word < packed_source_words; ++word)
            if (word < degree_words)
                fan_in[word] = aggregate[aggregate_plan_head + word * lanes + lane];
    }
    #pragma unroll
    for (unsigned row = 0; row < cached_rows; ++row)
        if (row < rows) sources[row] = source_ids[row * lanes + lane];
    while (!finished(done, lane)) {
        unsigned masks[cached_rows];
        // Issue independent global loads before consuming their values.
        #pragma unroll
        for (unsigned row = 0; row < cached_rows; ++row)
            if (row < rows) masks[row] = receive(global_boxes, sources[row]);
        if constexpr (forward_output) {
            // Forward independent local words before consuming the inbound loads.
            if (lane < roi_count) {
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(local_boxes + lane));
                unsigned mask;
                asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];"
                             : "=r"(mask) : "r"(address) : "memory");
                publish_global<true>(global_boxes, first_roi + lane, mask);
            }
        }
        if constexpr (aggregate_remote) {
            // Only this relay warp uses the scratch counts. The two warp
            // fences bracket the gather; compute sees one atomic packed sum.
            #pragma unroll
            for (unsigned row = 0; row < cached_rows; ++row) {
                if (row < rows) {
                    store_word(mirrors + row * lanes + lane,
                               sources[row] == empty_source ? 0 : __popc(masks[row]));
                }
            }
            __syncwarp(full_warp);
            unsigned incoming = 0;
            #pragma unroll
            for (unsigned word = 0; word < packed_source_words; ++word) {
                if (word < degree_words) {
                    const unsigned packed = fan_in[word];
                    #pragma unroll
                    for (unsigned i = 0; i < sources_per_word; ++i) {
                        const unsigned index = (packed >> (8 * i)) & 0xff;
                        incoming += load_word(mirrors + index);
                    }
                }
            }
            __syncwarp(full_warp);
            const unsigned first = destination & 31;
            const unsigned count = destination >> 5;
            const unsigned a = __shfl_sync(full_warp, incoming, first);
            const unsigned b = __shfl_sync(full_warp, incoming, first + 1);
            const unsigned c = __shfl_sync(full_warp, incoming, first + 2);
            const unsigned packed = a | (b << current_bits) |
                ((count == 3 ? c : 0) << (2 * current_bits));
            if (lane < compute_warps) store_word(mirrors + aggregate_inputs + lane, packed);
        } else {
            #pragma unroll
            for (unsigned row = 0; row < cached_rows; ++row)
                if (row < rows) publish(mirrors, sources[row], masks[row]);
        }
        ++rounds;
#if HYBRID_REGION_RELAY_IDLE_NS > 0
        __nanosleep(HYBRID_REGION_RELAY_IDLE_NS);
#endif
    }
    if (rounds_out && lane == 0) *rounds_out = rounds;
}

} // namespace region_snn
