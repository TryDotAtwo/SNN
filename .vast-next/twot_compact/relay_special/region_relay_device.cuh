#pragma once

#include "hybrid_cta_layout.hpp"
#include "region_graph.hpp"

#ifndef HYBRID_REGION_RELAY_IDLE_NS
#define HYBRID_REGION_RELAY_IDLE_NS 0
#endif
#ifndef HYBRID_REGION_RELAY_FINISH_PERIOD
#define HYBRID_REGION_RELAY_FINISH_PERIOD 1
#endif
#ifndef HYBRID_REGION_RELAY_IDLE_PERIOD
#define HYBRID_REGION_RELAY_IDLE_PERIOD 1
#endif
#ifndef HYBRID_REGION_RELAY_FORWARD_OUTPUT
#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 0
#endif
#ifndef HYBRID_REGION_MAILBOX_STRIDE_WORDS
#define HYBRID_REGION_MAILBOX_STRIDE_WORDS (HYBRID_REGION_COMPUTE_WARPS <= 11 ? 1 : HYBRID_CTA_MAILBOX_STRIDE_WORDS)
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
constexpr unsigned finish_period = HYBRID_REGION_RELAY_FINISH_PERIOD;
constexpr unsigned idle_period = HYBRID_REGION_RELAY_IDLE_PERIOD;
static_assert(compute_warps < lanes);
static_assert(finish_period != 0 && (finish_period & (finish_period - 1)) == 0);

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

__device__ __forceinline__ void publish(uint32_t* mirrors, unsigned source, unsigned slot, unsigned value) {
    if (source != empty_source) {
        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(mirrors + slot));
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

template<unsigned Rows>
__device__ __forceinline__ void fixed_relay(const uint32_t* source_ids, uint32_t* global_boxes,
                                            uint32_t* mirrors, uint32_t* done, uint32_t* rounds_out,
                                            const uint32_t* local_boxes, unsigned first_roi, unsigned roi_count) {
    using namespace relay_detail;
    const unsigned lane = threadIdx.x & (lanes - 1);
    const uint32_t* read_address[Rows ? Rows : 1];
    const unsigned first_mirror = static_cast<unsigned>(__cvta_generic_to_shared(mirrors + lane));
    #pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        const unsigned source = source_ids[r * lanes + lane];
        read_address[r] = global_boxes + mailbox_word_offset<true>(source == empty_source ? 0 : source);
    }
    unsigned rounds = 0;
    for (;;) {
        if ((rounds & (finish_period - 1)) == 0 && finished(done, lane)) break;
        unsigned masks[Rows ? Rows : 1];
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];"
                         : "=r"(masks[r]) : "l"(read_address[r]) : "memory");
        if constexpr (forward_output) {
            if (lane < roi_count) {
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(local_boxes + lane));
                unsigned mask;
                asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];"
                             : "=r"(mask) : "r"(addr) : "memory");
                publish_global<true>(global_boxes, first_roi + lane, mask);
            }
        }
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            // The lowered plan never reads padding slots, and all 128 are allocated.
            asm volatile("st.relaxed.cta.shared.u32 [%0],%1;" ::
                         "r"(first_mirror + r * lanes * unsigned(sizeof(unsigned))), "r"(masks[r]) : "memory");
        }
        ++rounds;
#if HYBRID_REGION_RELAY_IDLE_NS > 0
        __nanosleep(HYBRID_REGION_RELAY_IDLE_NS);
#endif
    }
    if (rounds_out && lane == 0) *rounds_out = rounds;
}

__device__ __forceinline__ void relay(const uint32_t* source_ids, unsigned source_count,
                                      uint32_t* global_boxes, uint32_t* mirrors,
                                      uint32_t* done, uint32_t* rounds_out,
                                      const uint32_t* local_boxes, unsigned first_roi, unsigned roi_count) {
    static_assert(relay_detail::cached_rows == 4);
    #define REGION_FIXED_RELAY(N) fixed_relay<N>(source_ids, global_boxes, mirrors, done, rounds_out, local_boxes, first_roi, roi_count)
    switch (source_count / relay_detail::lanes) {
        case 0: REGION_FIXED_RELAY(0); break;
        case 1: REGION_FIXED_RELAY(1); break;
        case 2: REGION_FIXED_RELAY(2); break;
        case 3: REGION_FIXED_RELAY(3); break;
        default: REGION_FIXED_RELAY(4); break;
    }
    #undef REGION_FIXED_RELAY
}

} // namespace region_snn



