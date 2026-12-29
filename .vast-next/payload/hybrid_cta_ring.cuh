#pragma once

#include <stdint.h>
#include "hybrid_cta_layout.hpp"

// Only warp zero of each CTA is sampled. All times use the GPU-wide timer.
struct alignas(8) CtaRingTraceSample {
    uint64_t before_store, after_store, after_apply;
    uint32_t sent, received, applied_pair_lane16, smid;
};
static_assert(sizeof(CtaRingTraceSample) == 40);

#ifdef __CUDACC__
namespace fast_warp {

__device__ __forceinline__ uint64_t cta_ring_time() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

template<int Route, bool Trace>
__device__ __forceinline__ unsigned cta_exchange(uint32_t* boxes, unsigned tick,
                                                  unsigned mask, CtaRingTraceSample* sample) {
    static_assert(Route == 10 || Route == 11);
    const unsigned dst = blockIdx.x;
    const unsigned src = Route == 10 ? dst : (dst ? dst - 1 : gridDim.x - 1);
    uint32_t* const outgoing = boxes + hybrid_cta::word_offset(dst);
    const uint32_t* const incoming = boxes + hybrid_cta::word_offset(src);
    const unsigned sent = Trace ? ((tick + 1u) << 16) | mask : mask;
    unsigned raw = 0;
    if constexpr (Trace) {
        if (threadIdx.x == 0) {
            const uint64_t before = cta_ring_time();
            asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" :: "l"(outgoing), "r"(sent) : "memory");
            const uint64_t after = cta_ring_time();
            asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(raw) : "l"(incoming) : "memory");
            unsigned smid;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
            sample->before_store = before;
            sample->after_store = after;
            sample->sent = sent;
            sample->received = raw;
            sample->smid = smid;
        }
    } else {
        // A single writer per CTA. The sole bridge warp loads one address
        // (one coalesced word); only its lane-zero observation is consumed.
        asm volatile("{ .reg .pred writer, bridge; .reg .u32 word;"
                     "setp.eq.u32 writer,%1,0; setp.lt.u32 bridge,%1,32; mov.u32 word,0;"
                     "@writer st.relaxed.gpu.global.u32 [%2],%4;"
                     "@bridge ld.relaxed.gpu.global.u32 word,[%3]; mov.u32 %0,word; }"
                     : "=r"(raw) : "r"(threadIdx.x), "l"(outgoing), "l"(incoming),
                       "r"(sent) : "memory");
    }
    // The shift maps the published low 16 bits onto destination lanes 16..31.
    return __shfl_sync(0xffffffffu, raw << 16, 0);
}

} // namespace fast_warp
#endif
