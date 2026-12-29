// A warp elects to skip the seven local edges independently for each module.
// External edges retain their original positions in the FP32 accumulation order.
namespace capacity_modular {
using warp_capacity::Moves;
using warp_capacity::external_input;

enum class Exchange { Local, Self, Ring, LaneSelf, LaneRing };

template<unsigned Slots, Exchange Mode>
__device__ __forceinline__ bool bridge_active(const unsigned (&masks)[Slots], const unsigned* page,
                                               unsigned s, unsigned lane, unsigned forward_base,
                                               unsigned reverse_base) {
    if ((Slots & (Slots - 1)) == 0) {
        const unsigned partner = s ^ 1u;
        const unsigned remote = page[((s & 1u) ? reverse_base : forward_base) + partner];
        const unsigned bits = (lane & 1u) ? masks[partner] : remote;
        return (bits >> lane) & 1u;
    }
    const unsigned next = (s + 1u) % Slots;
    const unsigned prev = (s + Slots - 1u) % Slots;
    const bool odd = (lane & 1u) != 0;
    const unsigned remote = page[odd ? reverse_base + prev : forward_base + next];
    // Selecting register values rather than indexing masks with a runtime
    // slot lets ptxas keep all local masks in registers.
    const unsigned local = odd ? masks[prev] : masks[next];
    const unsigned bits = (lane & 2u) ? local : remote;
    return (bits >> (lane ^ 1u)) & 1u;
}

template<unsigned Slots, unsigned Cached, Exchange Mode = Exchange::Local>
__device__ __forceinline__ void run(const float* __restrict__ weights, unsigned* __restrict__ output,
                                    unsigned groups, unsigned ticks, unsigned stimulus) {
    constexpr bool lane_exchange = Mode == Exchange::LaneSelf || Mode == Exchange::LaneRing;
    constexpr bool read_self = Mode == Exchange::Self || Mode == Exchange::LaneSelf;
    constexpr bool xor_slots = (Slots & (Slots - 1)) == 0;
    constexpr unsigned page_stride = lane_exchange ? LANES / 2 : Slots;
    constexpr unsigned nodes = Slots * LANES;
    constexpr unsigned local_edges = BRIDGE_INDEX;
    static_assert(local_edges == 7 && Cached < DEGREE, "expected the fit14 edge layout");
    const unsigned tid = threadIdx.x;
    const unsigned group = (blockIdx.x * blockDim.x + tid) / LANES;
    const unsigned warp = tid / LANES;
    const unsigned block_warps = blockDim.x / LANES;
    if (Mode == Exchange::Local) {
        if (group >= groups) return;
    } else {
        // Interwarp routing requires a complete component. Every live thread
        // in a block takes all barriers, including on the last timestep.
        if (Slots < 2 || block_warps < 2 || (blockIdx.x + 1u) * block_warps > groups) return;
    }
    const unsigned lane = tid % LANES;
    extern __shared__ float modular_cache[];
    volatile float* shared_weights = modular_cache + (tid / LANES) * Slots * Cached * LANES;
    unsigned* pages = reinterpret_cast<unsigned*>(modular_cache + blockDim.x * Slots * Cached);
    const unsigned forward = read_self ? warp : (warp+1 == block_warps ? 0u : warp+1);
    const unsigned reverse = read_self ? warp : (warp == 0 ? block_warps-1 : warp-1);
    const unsigned page_words = block_warps * page_stride;
    const bool bridge_lane = xor_slots ? !(lane & 1u) : !(lane & 2u);
    const unsigned packed_lane = xor_slots ? lane / 2u : (lane / 4u) * 2u + (lane & 1u);
    const unsigned source_lane = xor_slots ? packed_lane : (packed_lane ^ 1u);
    unsigned last_spikes = 0;
    float w[Slots][DEGREE-Cached];
    float v[Slots] = {};
    unsigned counts[Slots] = {}, masks[Slots] = {};
    #pragma unroll
    for (unsigned s=0; s<Slots; ++s) {
        #pragma unroll
        for (unsigned e=0; e<DEGREE; ++e) {
            const float value = weights[(static_cast<unsigned long long>(group)*DEGREE + e)*nodes + s*LANES + lane];
            if (e<Cached) shared_weights[(s*Cached+e)*LANES+lane] = value;
            else w[s][e-Cached] = value;
        }
    }
    for (unsigned t=0; t<ticks; ++t) {
        unsigned* page = pages + (t & 1u) * page_words;
        if (Mode != Exchange::Local) {
            if (lane_exchange) {
                if (bridge_lane) {
                    static_cast<volatile unsigned*>(page)[warp*page_stride+packed_lane] = last_spikes;
                }
            } else if (lane == 0) {
                #pragma unroll
                for (unsigned s=0; s<Slots; ++s) page[warp*Slots+s] = masks[s];
            }
            // Reads use the just-published page; next tick writes the other
            // page. This barrier also orders all reads of the older page.
            __syncthreads();
        }
        unsigned incoming_forward = 0, incoming_reverse = 0;
        if (lane_exchange && bridge_lane) {
            // XOR slot pairs consume opposite neighbors according to the slot,
            // while cyclic slot pairs choose one neighbor by lane parity.
            const volatile unsigned* mailbox = page;
            const unsigned p = !xor_slots && (lane & 1u) ? reverse : forward;
            incoming_forward = mailbox[p*page_stride+source_lane];
            if (xor_slots) {
                incoming_reverse = read_self ? incoming_forward : mailbox[reverse*page_stride+source_lane];
            }
        }
        last_spikes = 0;
        unsigned next[Slots];
        #pragma unroll
        for (unsigned s=0; s<Slots; ++s) {
            const unsigned node = group*nodes + s*LANES + lane;
            float current = external_input(node,t,stimulus);
            if (masks[s]) {
                #pragma unroll
                for (unsigned e=0; e<local_edges; ++e) {
                    const unsigned bit = 1u << ((lane + Moves<Slots>::at(e)) % LANES);
                    if (masks[s] & bit) {
                        if (e<Cached) current += shared_weights[(s*Cached+e)*LANES+lane];
                        else current += w[s][e-Cached];
                    }
                }
            }
            #pragma unroll
            for (unsigned e=local_edges; e<DEGREE; ++e) {
                const unsigned code = Moves<Slots>::at(e);
                bool fired;
                if (lane_exchange && Slots > 1 && e == BRIDGE_INDEX && bridge_lane) {
                    if (xor_slots) {
                        const unsigned source = (s & 1u) ? incoming_reverse : incoming_forward;
                        fired = (source >> (s ^ 1u)) & 1u;
                    } else {
                        const unsigned partner = lane & 1u ? (s + Slots - 1u) % Slots : (s + 1u) % Slots;
                        fired = (incoming_forward >> partner) & 1u;
                    }
                } else if (!lane_exchange && Mode != Exchange::Local && Slots > 1 && e == BRIDGE_INDEX) {
                    fired = bridge_active<Slots, Mode>(masks, page, s, lane, forward*Slots, reverse*Slots);
                } else {
                    fired = warp_capacity::active_source(masks, s, lane, e, code);
                }
                if (fired) {
                    if (e<Cached) current += shared_weights[(s*Cached+e)*LANES+lane];
                    else current += w[s][e-Cached];
                }
            }
            const float u = fmaf(LEAK,v[s],current);
            const bool fired = u >= THRESHOLD;
            counts[s] += fired;
            v[s] = u - fired;
            next[s] = __ballot_sync(0xffffffffu,fired);
            if (lane_exchange) last_spikes |= static_cast<unsigned>(fired) << s;
        }
        #pragma unroll
        for (unsigned s=0; s<Slots; ++s) masks[s]=next[s];
    }
    #pragma unroll
    for (unsigned s=0; s<Slots; ++s) {
        const unsigned long long node = static_cast<unsigned long long>(group)*nodes+s*LANES+lane;
        output[2*node]=__float_as_uint(v[s]);
        output[2*node+1]=counts[s];
    }
}
}
#define MODULAR_ENTRY(N,S,MODE,C) \
extern "C" __global__ void cap_##MODE##_##N(const float* weights,unsigned* out,unsigned groups,unsigned ticks,unsigned stimulus) { \
    capacity_modular::run<S,C>(weights,out,groups,ticks,stimulus); \
}
#define MODULAR_SIZE(S,N) MODULAR_ENTRY(N,S,modular,0) MODULAR_ENTRY(N,S,modcache,CAP_CACHE_EDGES)
CAP_EACH_SIZE(MODULAR_SIZE)
#undef MODULAR_SIZE
#undef MODULAR_ENTRY



#ifdef CAP_BLOCK_RING
#define CAP_RING_ENTRY(S,N,NAME,MODE) \
extern "C" __global__ void cap_##NAME##_##N(const float* weights, unsigned* out, unsigned groups, unsigned ticks, unsigned stimulus) { \
    capacity_modular::run<S,CAP_CACHE_EDGES,capacity_modular::Exchange::MODE>(weights,out,groups,ticks,stimulus); \
}
#define CAP_RING_SIZE(S,N) \
CAP_RING_ENTRY(S,N,modself,Self) \
CAP_RING_ENTRY(S,N,modring,Ring) \
CAP_RING_ENTRY(S,N,modlaneself,LaneSelf) \
CAP_RING_ENTRY(S,N,modlane,LaneRing)
CAP_EACH_SIZE(CAP_RING_SIZE)
#undef CAP_RING_SIZE
#undef CAP_RING_ENTRY
#endif

