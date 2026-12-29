#ifndef CAP_CACHE_EDGES
#define CAP_CACHE_EDGES 6
#endif

namespace warp_capacity {
enum class Mode { Skip, Eager, Cached, Serial, SkipCache };

template<unsigned Slots> struct Moves;
#define CAP_MOVES(S, N) \
template<> struct Moves<S> { \
    __device__ __forceinline__ static unsigned at(unsigned edge) { \
        constexpr unsigned table[] = {MOVES_##S}; \
        static_assert(sizeof(table) / sizeof(unsigned) == DEGREE, "one move per edge"); \
        return table[edge]; \
    } \
};
CAP_EACH_SIZE(CAP_MOVES)

template<unsigned Slots>
__device__ __forceinline__ bool active_source(const unsigned (&masks)[Slots], unsigned s,
                                               unsigned lane, unsigned e, unsigned move) {
    const unsigned stride = move / LANES;
    const unsigned offset = move % LANES;
    if ((Slots & (Slots - 1)) == 0) {
        return (masks[s ^ stride] >> ((lane + offset) % LANES)) & 1u;
    }
    if (e == BRIDGE_INDEX) {
        // Both slot indices fold during unrolling. Select the register value
        // after the lookup, so lane parity never indexes a register array.
        const unsigned forward = masks[(s + 1) % Slots];
        const unsigned reverse = masks[(s + Slots - 1) % Slots];
        const unsigned mask = (lane & 1u) ? reverse : forward;
        return (mask >> (lane ^ 1u)) & 1u;
    }
    const unsigned partner = offset < LANES / 2 ? (s + stride) % Slots
                                                : (s + Slots - stride) % Slots;
    return (masks[partner] >> ((lane + offset) % LANES)) & 1u;
}

__device__ __forceinline__ float external_input(unsigned node, unsigned tick, unsigned stimulus) {
    unsigned h = (node + 1u) * NODE_HASH ^ (tick + 1u) * TICK_HASH;
    h = (h ^ (h >> MIX_SHIFT)) * MIX_HASH;
    return (h ^ (h >> FINAL_SHIFT)) % STIMULUS_LEVELS < stimulus ? PULSE : 0.0f;
}

template<unsigned Slots, Mode M>
__device__ __forceinline__ void run(const float* __restrict__ weights, unsigned* __restrict__ output,
                                    unsigned groups, unsigned ticks, unsigned stimulus) {
    constexpr unsigned neurons = Slots * LANES;
    constexpr unsigned cached = (M == Mode::Cached || M == Mode::SkipCache) ? CAP_CACHE_EDGES : 0;
    static_assert(cached < DEGREE, "resident weight suffix must be nonempty");
    static_assert(Slots <= 32 && LANES == 32, "one bit per neuron slot");
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % LANES;
    const unsigned group = (blockIdx.x * blockDim.x + tid) / LANES;
    if (group >= groups) return;
    const unsigned base = group * neurons + lane;
    // Each thread owns its columns, including the shared weights. No thread
    // consumes weights or spikes published by another warp in this block.
    extern __shared__ float weight_planes[];
    volatile float* shared_weights = weight_planes + (tid / LANES) * (Slots * cached * LANES) + lane;
    float reg[Slots][DEGREE - cached];
    float voltage[Slots] = {};
    unsigned counts[Slots] = {};
    #pragma unroll
    for (unsigned s = 0; s < Slots; ++s) {
        #pragma unroll
        for (unsigned e = 0; e < DEGREE; ++e) {
            unsigned long long row = static_cast<unsigned long long>(group) * DEGREE + e;
            float w = weights[row * neurons + s * LANES + lane];
            if (e < cached) shared_weights[(s * cached + e) * LANES] = w;
            else reg[s][e - cached] = w;
        }
    }

    // The serial schedule packs the last spikes into one register. The other
    // schedules keep four (or more) independent FP32 update chains in flight.
    unsigned previous = 0;
    float spikes[Slots] = {};
    for (unsigned tick = 0; tick < ticks; ++tick) {
        unsigned masks[Slots];
        unsigned activity = 0;
        #pragma unroll
        for (unsigned s = 0; s < Slots; ++s) {
            const bool fired = M == Mode::Serial || M == Mode::Cached
                               ? ((previous >> s) & 1u) != 0 : spikes[s] != 0.0f;
            masks[s] = __ballot_sync(0xffffffffu, fired);
            activity |= masks[s];
        }
        if (M == Mode::Serial || M == Mode::Cached) {
            previous = 0;
            #pragma unroll
            for (unsigned s = 0; s < Slots; ++s) {
                float v = external_input(base + s * LANES, tick, stimulus);
                if (activity) {
                    #pragma unroll
                    for (unsigned e = 0; e < DEGREE; ++e) {
                        const unsigned move = Moves<Slots>::at(e);
                        if (active_source(masks, s, lane, e, move)) {
                            if (e < cached) v += shared_weights[(s * cached + e) * LANES];
                            else v += reg[s][e - cached];
                        }
                    }
                }
                v = fmaf(LEAK, voltage[s], v);
                const bool fired = v >= THRESHOLD;
                voltage[s] = v - fired;
                counts[s] += fired;
                previous |= static_cast<unsigned>(fired) << s;
            }
        } else {
            float current[Slots];
            #pragma unroll
            for (unsigned s = 0; s < Slots; ++s)
                current[s] = external_input(base + s * LANES, tick, stimulus);
            if (M == Mode::Eager || activity) {
                #pragma unroll
                for (unsigned s = 0; s < Slots; ++s) {
                    #pragma unroll
                    for (unsigned e = 0; e < DEGREE; ++e) {
                        const unsigned move = Moves<Slots>::at(e);
                        const unsigned partner = s ^ (move / LANES);
                        const unsigned offset = move % LANES;
                        if ((Slots & (Slots - 1)) != 0) {
                            if (active_source(masks, s, lane, e, move)) {
                                if (e < cached) current[s] += shared_weights[(s * cached + e) * LANES];
                                else current[s] += reg[s][e - cached];
                            }
                        } else if (cached == 0) {
                            if (offset == 0) {
                                current[s] = fmaf(reg[s][e], spikes[partner], current[s]);
                            } else if (masks[partner] & (1u << ((lane + offset) % LANES))) {
                                current[s] += reg[s][e];
                            }
                        } else if (offset == 0) {
                            const float w = e < cached ? shared_weights[(s * cached + e) * LANES] : reg[s][e - cached];
                            current[s] = fmaf(w, spikes[partner], current[s]);
                        } else if (masks[partner] & (1u << ((lane + offset) % LANES))) {
                            if (e < cached) current[s] += shared_weights[(s * cached + e) * LANES];
                            else current[s] += reg[s][e - cached];
                        }
                    }
                }
            }
            #pragma unroll
            for (unsigned s = 0; s < Slots; ++s) {
                const float v = fmaf(LEAK, voltage[s], current[s]);
                const bool fired = v >= THRESHOLD;
                voltage[s] = v - fired;
                spikes[s] = fired;
                counts[s] += fired;
            }
        }
    }
    #pragma unroll
    for (unsigned s = 0; s < Slots; ++s) {
        const unsigned node = base + s * LANES;
        output[2ull * node] = __float_as_uint(voltage[s]);
        output[2ull * node + 1] = counts[s];
    }
}
} // namespace warp_capacity

#define CAP_ENTRY(S, N, NAME, MODE) \
extern "C" __global__ void cap_##NAME##_##N(const float* weights, unsigned* output, \
                                            unsigned groups, unsigned ticks, unsigned stimulus) { \
    warp_capacity::run<S, warp_capacity::Mode::MODE>(weights, output, groups, ticks, stimulus); \
}
#define CAP_SIZE(S, N) \
CAP_ENTRY(S, N, skip, Skip) \
CAP_ENTRY(S, N, eager, Eager) \
CAP_ENTRY(S, N, cached, Cached) \
CAP_ENTRY(S, N, skipcache, SkipCache) \
CAP_ENTRY(S, N, serial, Serial)
CAP_EACH_SIZE(CAP_SIZE)




