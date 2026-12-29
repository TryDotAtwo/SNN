#pragma once

#include "hybrid_cta_layout.hpp"
#include "region_graph.hpp"

#ifndef HYBRID_REGION_RELAY_IDLE_NS
#define HYBRID_REGION_RELAY_IDLE_NS 0
#endif
#ifndef HYBRID_REGION_RELAY_FORWARD_OUTPUT
#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 0
#endif
#ifndef HYBRID_REGION_COLOR_MIRRORS
#define HYBRID_REGION_COLOR_MIRRORS 0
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
constexpr bool color_mirrors = HYBRID_REGION_COLOR_MIRRORS != 0;
constexpr unsigned mirror_count = color_mirrors ? source_capacity : region_graph::roi_count;
constexpr unsigned source_bits = 10;
constexpr unsigned source_mask = (1u << source_bits) - 1;
static_assert(region_graph::roi_count - 1 <= source_mask);
static_assert(compute_warps < lanes);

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
    [[maybe_unused]] unsigned mirror_slots[cached_rows];
    #pragma unroll
    for (unsigned row = 0; row < cached_rows; ++row) {
        if (row < rows) {
            const unsigned id = source_ids[row * lanes + lane];
            if constexpr (color_mirrors) {
                sources[row] = id == empty_source ? empty_source : id & source_mask;
                mirror_slots[row] = id == empty_source ? empty_source : id >> source_bits;
            } else {
                sources[row] = id;
            }
        }
    }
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
        #pragma unroll
        for (unsigned row = 0; row < cached_rows; ++row)
            if (row < rows) {
                if constexpr (color_mirrors) publish(mirrors, mirror_slots[row], masks[row]);
                else publish(mirrors, sources[row], masks[row]);
            }
        ++rounds;
#if HYBRID_REGION_RELAY_IDLE_NS > 0
        __nanosleep(HYBRID_REGION_RELAY_IDLE_NS);
#endif
    }
    if (rounds_out && lane == 0) *rounds_out = rounds;
}

} // namespace region_snn
