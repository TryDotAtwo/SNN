#pragma once

#include <stdint.h>
#include "hybrid_cta_ring.cuh"
#ifndef HYBRID_RING_PAIRED_PORTS
#define HYBRID_RING_PAIRED_PORTS 0
#endif
static_assert(HYBRID_RING_PAIRED_PORTS == 0 || HYBRID_RING_PAIRED_PORTS == 1);
#ifndef HYBRID_RING_FAST_FULL_BALLOT
#define HYBRID_RING_FAST_FULL_BALLOT 0
#endif
static_assert(HYBRID_RING_FAST_FULL_BALLOT == 0 || HYBRID_RING_FAST_FULL_BALLOT == 1);

// Diagnostics are sampled on the sender/receiver CTA's SM. Packet generation
// is tick+1, allowing 65,535 steps per launch with zero reserved for startup.
struct alignas(8) RingTraceSample {
    uint64_t before_store, after_store, after_apply;
    uint32_t sent, accepted_prev, accepted_next, raw_prev, raw_next, applied_pair_lane0;
};
static_assert(sizeof(RingTraceSample) == 48);

#ifdef __CUDACC__
namespace fast_warp {

struct RingReader {
    unsigned local, prev, next;
    unsigned last_prev, last_next;
};

__device__ __forceinline__ unsigned ring_load(unsigned addr) {
    unsigned word;
    asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];" : "=r"(word) : "r"(addr) : "memory");
    return word;
}

__device__ __forceinline__ void ring_store(unsigned addr, unsigned word) {
    asm volatile("st.relaxed.cta.shared.u32 [%0],%1;" :: "r"(addr), "r"(word) : "memory");
}

__device__ __forceinline__ uint64_t ring_clock() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) :: "memory");
    return value;
}

template<int Route>
__device__ __forceinline__ RingReader ring_init(unsigned* boxes) {
    static_assert((Route >= 1 && Route <= 7) || (Route >= 9 && Route <= 12));
    const unsigned warp = threadIdx.x / 32;
    const unsigned count = blockDim.x / 32 - (Route == 12);
    const unsigned prev = Route == 1 ? warp : (warp ? warp - 1 : count - 1);
    const unsigned next = Route == 1 ? warp : (warp + 1 == count ? 0 : warp + 1);
    constexpr bool paired = Route <= 4 && HYBRID_RING_PAIRED_PORTS;
    constexpr unsigned ports = 1 + paired;
    const unsigned lane = threadIdx.x & 31;
    const unsigned port = paired ? (lane & 1) : 0;
    const unsigned local = unsigned(__cvta_generic_to_shared(boxes + warp * ports + port));
    if constexpr (Route != 12) {
        if (lane < ports) ring_store(local, 0u);
        __syncthreads();
    }
    if constexpr (paired || Route == 5) {
        const unsigned source = lane & 1 ? next : prev;
        return {local, unsigned(__cvta_generic_to_shared(boxes + ports * source + port)), 0u, 0u, 0u};
    } else {
        return {local, unsigned(__cvta_generic_to_shared(boxes + prev)),
                unsigned(__cvta_generic_to_shared(boxes + next)), 0u, 0u};
    }
}

// Route 5 publishes one mailbox word per warp. A single load reads the two
// source addresses in separate banks. Only the two designated lanes supply
// values to the receiver, preserving one aligned snapshot per direction.
template<int Route, bool Trace>
__device__ __forceinline__ unsigned ring_native(const RingReader& r, unsigned tick,
                                                  bool source_fired, unsigned lane,
                                                  RingTraceSample* sample) {
    static_assert(Route >= 5 && Route <= 8 && (!Trace || Route == 5));
    const unsigned mask = __ballot_sync(0xffffffffu, source_fired) & 0xffffu;
    if constexpr (Route == 8) return mask * 0x00010001u;
    const unsigned sent = Trace ? ((tick + 1u) << 16) | mask : mask;
    uint64_t before = 0, after = 0;
    if constexpr (Trace) before = ring_clock();
    asm volatile("{ .reg .pred leader; setp.eq.u32 leader,%0,0;"
                 "@leader st.relaxed.cta.shared.u32 [%1],%2; }"
                 :: "r"(lane), "r"(r.local), "r"(sent) : "memory");
    if constexpr (Route == 6) return 0;
    if constexpr (Trace) after = ring_clock();
    if constexpr (Route == 7) {
        // PTX volatile loads have an observable access even with no users of
        // the returned bits. Plain relaxed loads here can disappear in ptxas.
        unsigned discard_left, discard_right;
        asm volatile("ld.volatile.shared.u32 %0,[%2]; ld.volatile.shared.u32 %1,[%3];"
                     : "=r"(discard_left), "=r"(discard_right)
                     : "r"(r.prev), "r"(r.next) : "memory");
        return 0;
    }
    const unsigned raw = ring_load(r.prev);
    const unsigned both = __reduce_or_sync(0xffffffffu,
        (raw & (lane < 2 ? 0xffffu : 0u)) << (16 * (lane & 1)));
    if constexpr (Trace) {
        const unsigned next = __shfl_sync(0xffffffffu, raw, 1);
        if (lane == 0) {
            sample->before_store = before;
            sample->after_store = after;
            sample->sent = sent;
            sample->raw_prev = sample->accepted_prev = raw;
            sample->raw_next = sample->accepted_next = next;
        }
    }
    return both;
}

template<int Route>
__device__ __forceinline__ unsigned ring_accept(unsigned received, unsigned& last) {
    if constexpr (Route >= 3) return received;
    const unsigned id = received >> 16;
    if (id <= last) return 0;
    last = id;
    return received;
}

template<bool Paired = HYBRID_RING_PAIRED_PORTS>
__device__ __forceinline__ unsigned ring_masks(unsigned lane, unsigned prev, unsigned next) {
    if constexpr (Paired) {
        const unsigned piece = lane < 2 ? ((prev & 0xffffu) << (16 * (lane & 1))) : 0u;
        return __reduce_or_sync(0xffffffffu, piece);
    } else {
        return __shfl_sync(0xffffffffu, (prev & 0xffffu) | (next << 16), 0);
    }
}

// In either layout, each reader of a self-loop reads its own preceding store.
// The low 16 bits identify firing source lanes.
template<int Route, bool Trace>
__device__ __forceinline__ void ring_exchange(RingReader& r, unsigned tick, unsigned firing,
                                               unsigned lane, RingTraceSample* sample,
                                               unsigned& prev_mask, unsigned& next_mask) {
    const unsigned mask = firing & 0xffffu;
    // Latest-value inference writes only the mask, including zero when silent.
    // Its diagnostic trace tags the same sample solely to measure provenance.
    constexpr bool publish_all = Route >= 9 && Route != 12 && HYBRID_RING_FAST_FULL_BALLOT && !Trace;
    const unsigned sent = publish_all ? firing :
        (Route >= 3 && !Trace ? mask : ((tick + 1u) << 16) | mask);
    if constexpr (Route < 9 && HYBRID_RING_PAIRED_PORTS) {
        // Lanes zero and one publish identical packets to two adjacent words
        // in the same store instruction, one per direction. The one load
        // reads two distinct banks. Only the corresponding lane feeds each port.
        uint64_t before = 0, after = 0;
        if constexpr (Trace) before = ring_clock();
        asm volatile("{ .reg .pred port; setp.lt.u32 port,%0,2;"
                     "@port st.relaxed.cta.shared.u32 [%1],%2; }"
                     :: "r"(lane), "r"(r.local), "r"(sent) : "memory");
        if constexpr (Trace) after = ring_clock();
        const unsigned raw = ring_load(r.prev);
        const unsigned accepted = ring_accept<Route>(raw, r.last_prev);
        if constexpr (Route == 4) {
            prev_mask = accepted;
            next_mask = 0;
        } else {
            const unsigned both = ring_masks(lane, accepted, 0u);
            prev_mask = both & 0xffffu;
            next_mask = both >> 16;
        }
        if constexpr (Trace) {
            const unsigned next_raw = __shfl_sync(0xffffffffu, raw, 1);
            const unsigned next_accepted = __shfl_sync(0xffffffffu, accepted, 1);
            if (lane == 0) {
                sample->before_store = before;
                sample->after_store = after;
                sample->sent = sent;
                sample->accepted_prev = accepted;
                sample->accepted_next = next_accepted;
                sample->raw_prev = raw;
                sample->raw_next = next_raw;
            }
        }
        return;
    }
    unsigned prev = 0, next = 0;
    if constexpr (Trace) {
        if (lane == 0) {
            const uint64_t before = ring_clock();
            ring_store(r.local, sent);
            const uint64_t after = ring_clock();
            const unsigned raw_prev = ring_load(r.prev), raw_next = ring_load(r.next);
            prev = ring_accept<Route>(raw_prev, r.last_prev);
            next = ring_accept<Route>(raw_next, r.last_next);
            sample->before_store = before;
            sample->after_store = after;
            sample->sent = sent;
            sample->accepted_prev = prev;
            sample->accepted_next = next;
            sample->raw_prev = raw_prev;
            sample->raw_next = raw_next;
        }
    } else {
        // The loads broadcast one shared word per warp. Only the publisher's
        // observations reach the SNN through the register shuffle below.
        unsigned raw_prev, raw_next;
        asm volatile("{ .reg .pred leader; .reg .u32 l,r;"
                     "setp.eq.u32 leader,%2,0;"
                     "@leader st.relaxed.cta.shared.u32 [%3],%6;"
                     "ld.relaxed.cta.shared.u32 l,[%4];"
                     "ld.relaxed.cta.shared.u32 r,[%5];"
                     "mov.u32 %0,l; mov.u32 %1,r; }"
                     : "=r"(raw_prev), "=r"(raw_next)
                     : "r"(lane), "r"(r.local), "r"(r.prev), "r"(r.next), "r"(sent) : "memory");
        prev = ring_accept<Route>(raw_prev, r.last_prev);
        next = ring_accept<Route>(raw_next, r.last_next);
    }
    if constexpr (Route == 4) {
        prev_mask = prev;
        next_mask = next;
    } else {
        const unsigned both = ring_masks<(Route < 9 && HYBRID_RING_PAIRED_PORTS)>(lane, prev, next);
        prev_mask = both & 0xffffu;
        next_mask = both >> 16;
    }
}

} // namespace fast_warp
#endif
