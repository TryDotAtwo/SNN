#pragma once

#include "hybrid_ring.cuh"

namespace fast_warp {

// Shared layout after the per-thread weights: one mailbox per compute warp,
// one inbox written by the relay, one stop word written by the gateway.
__device__ __forceinline__ unsigned shared_address(const unsigned* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void relay_finish(unsigned* inbox) {
    const unsigned addr = shared_address(inbox + 1);
    asm volatile("st.release.cta.shared.u32 [%0],1;" :: "r"(addr) : "memory");
}

// Executed by a single lane of the dedicated relay warp. An outstanding
// remote read can stall this lane but cannot block the neuron update loop.
__device__ __forceinline__ void serve_relay(unsigned* boxes, unsigned compute_warps,
                                            unsigned* global_boxes) {
    const unsigned outbox = shared_address(boxes);
    const unsigned inbox = shared_address(boxes + compute_warps);
    const unsigned stop = shared_address(boxes + compute_warps + 1);
    const unsigned prev = blockIdx.x == 0 ? gridDim.x - 1 : blockIdx.x - 1;
    unsigned* dst = global_boxes + hybrid_cta::word_offset(blockIdx.x);
    const unsigned* src = global_boxes + hybrid_cta::word_offset(prev);
    while (!ring_load(stop)) {
        const unsigned sent = ring_load(outbox);
        unsigned received;
        asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" :: "l"(dst), "r"(sent) : "memory");
        asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(received) : "l"(src) : "memory");
        ring_store(inbox, received);
    }
    // Acquire the gateway's stop once. Its last shared publication is now
    // visible and can be forwarded even if the relay missed the final tick.
    unsigned finished;
    asm volatile("ld.acquire.cta.shared.u32 %0,[%1];" : "=r"(finished) : "r"(stop) : "memory");
    if (finished) {
        const unsigned sent = ring_load(outbox);
        asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" :: "l"(dst), "r"(sent) : "memory");
    }
}

// Called by warp 0 only. All its consumers take the same complete packet.
template<bool Trace>
__device__ __forceinline__ unsigned relay_sample(unsigned* inbox, unsigned tick, unsigned mask,
                                                CtaRingTraceSample* sample, uint64_t before) {
    const unsigned lane = threadIdx.x & 31;
    unsigned raw = 0;
    if (lane == 0) {
        const uint64_t after = Trace ? cta_ring_time() : 0;
        raw = ring_load(shared_address(inbox));
        if constexpr (Trace) {
            sample->before_store = before;
            sample->after_store = after;
            sample->sent = ((tick + 1u) << 16) | (mask & 0xffffu);
            sample->received = raw;
            unsigned smid;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
            sample->smid = smid;
        }
    }
    return __shfl_sync(0xffffffffu, raw << 16, 0);
}

// The first shared load serves two addresses. Lane 0 reads the local
// predecessor for receiving lanes 0..15. Lane 1 of warp 0 reads the remote
// inbox for receiving lanes 16..31. The local successor feeds group 1 only
// on lanes 0..15, so it is always observed through lane 0.
__device__ __forceinline__ void relay_collect(RingReader ring, unsigned* inbox, unsigned mask,
                                              unsigned lane, unsigned& prev, unsigned& next) {
    const unsigned addr = threadIdx.x == 1 ? shared_address(inbox) : ring.prev;
    const unsigned sent = mask & 0xffffu;
    unsigned incoming, successor;
    asm volatile("{ .reg .pred p; .reg .u32 l,r; setp.eq.u32 p,%2,0;"
                 "@p st.relaxed.cta.shared.u32 [%3],%6;"
                 "ld.relaxed.cta.shared.u32 l,[%4]; ld.relaxed.cta.shared.u32 r,[%5];"
                 "mov.u32 %0,l; mov.u32 %1,r; }"
                 : "=r"(incoming), "=r"(successor)
                 : "r"(lane), "r"(ring.local), "r"(addr), "r"(ring.next), "r"(sent) : "memory");
    const unsigned local = (incoming & 0xffffu) | (successor << 16);
    const unsigned word = lane == 0 ? local : (threadIdx.x == 1 ? incoming : 0u);
    const unsigned collected = __shfl_sync(0xffffffffu, word, lane >> 4);
    prev = (collected & 0xffffu) << (lane & 16);
    next = collected >> 16;
}

} // namespace fast_warp
