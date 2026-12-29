enum ExchangePolicy {
    Independent, Scalar, Coalesced, LocalSkip, LocalSkipMasked, SelfMasked, ScalarMasked, TileMasked, TileSelf
};

template <bool Ballot, bool SkipSilent, bool TraceSm = false, ExchangePolicy Exchange = Independent, unsigned BlockWarps = 0, unsigned SharedEdges = 0>
__device__ void run_warp(
    const float* __restrict__ weights, unsigned* __restrict__ result,
    unsigned groups, unsigned ticks, unsigned stimulus
) {
    constexpr bool tile_barrier = Exchange == TileMasked || Exchange == TileSelf;
    constexpr bool read_self = Exchange == SelfMasked || Exchange == TileSelf;
    constexpr bool skip_local = Exchange == LocalSkip || Exchange == LocalSkipMasked || read_self || tile_barrier;
    constexpr bool mask_remote = Exchange == ScalarMasked || Exchange == LocalSkipMasked || read_self || tile_barrier;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned group = thread / LANES;
    const unsigned lane = threadIdx.x % LANES;
    // Shared launches contain complete four-warp tiles. All live warps reach every barrier.
    if (group >= groups) return;
    extern __shared__ unsigned exchange[];
    const unsigned warp = threadIdx.x / warpSize;
    const unsigned moves[] = { /*MOVES*/ };
    constexpr unsigned register_edges = DEGREE - SharedEdges;
    static_assert(SharedEdges <= BRIDGE_INDEX, "bridge weight must be register resident");
    float w[SLOTS][register_edges];
    float* cached = reinterpret_cast<float*>(exchange + 2 * BlockWarps * SLOTS);
    float voltage[SLOTS] = {};
    float spike[SLOTS] = {};
    unsigned count[SLOTS] = {};
    #pragma unroll
    for (unsigned slot = 0; slot < SLOTS; ++slot) {
        #pragma unroll
        for (unsigned edge = 0; edge < DEGREE; ++edge) {
            const float value = weights[(static_cast<unsigned long long>(group) * DEGREE + edge) * NODES + slot * LANES + lane];
            if (edge < SharedEdges) {
                cached[(slot * SharedEdges + edge) * (BlockWarps * LANES) + threadIdx.x] = value;
            } else {
                w[slot][edge - SharedEdges] = value;
            }
        }
    }
    for (unsigned tick = 0; tick < ticks; ++tick) {
        float current[SLOTS];
        #pragma unroll
        for (unsigned slot = 0; slot < SLOTS; ++slot) {
            const unsigned node = group * NODES + slot * LANES + lane;
            unsigned hash = (node + 1u) * NODE_HASH ^ (tick + 1u) * TICK_HASH;
            hash = (hash ^ (hash >> MIX_SHIFT)) * MIX_HASH;
            current[slot] = ((hash ^ (hash >> FINAL_SHIFT)) % STIMULUS_LEVELS) < stimulus ? PULSE : 0.0f;
        }
        unsigned packed[SLOTS];
        if (Ballot) {
            #pragma unroll
            for (unsigned slot = 0; slot < SLOTS; ++slot) {
                packed[slot] = __ballot_sync(0xffffffffu, spike[slot] != 0.0f);
            }
        }
        unsigned remote[SLOTS] = {};
        unsigned remote_active = 0;
        if (Exchange) {
            unsigned* page = exchange + (tick & 1u) * (blockDim.x / warpSize) * SLOTS;
            if (Exchange != Coalesced) {
                if (lane == 0) {
                    #pragma unroll
                    for (unsigned s = 0; s < SLOTS; ++s) page[SLOTS * warp + s] = packed[s];
                }
            } else if (lane < SLOTS) {
                page[SLOTS * warp + lane] = ((lane & 2) ? ((lane & 1) ? packed[3] : packed[2]) : ((lane & 1) ? packed[1] : packed[0]));
            }
            if (tile_barrier) {
                // A distinct named CTA barrier for each complete four-warp tile.
                const unsigned barrier_id = 1u + warp / TILE_WARPS;
                asm volatile("bar.sync %0, %1;" :: "r"(barrier_id), "n"(TILE_WARPS * LANES) : "memory");
            } else {
                __syncthreads();
            }
            #pragma unroll
            for (unsigned s = 0; s < SLOTS; ++s) {
                unsigned axis = s / PEER_SLOTS;
                if (BlockWarps > 4) {
                    constexpr unsigned dimensions = BlockWarps == 8 ? 3 : BlockWarps == 16 ? 4 : 5;
                    const unsigned rank = (s / PEER_SLOTS) * (LANES / BRIDGE_LANE_STRIDE)
                                        + lane / BRIDGE_LANE_STRIDE;
                    axis = rank * dimensions / LANES;
                }
                const unsigned source_warp = read_self ? warp : (warp ^ (1u << axis));
                remote[s] = page[SLOTS * source_warp + s];
                remote_active |= remote[s];
            }
        }
        // The bridge reads only even lanes. Odd-lane spikes cannot wake a remote receiver.
        if (mask_remote) remote_active &= 0x55555555u;
        if (!SkipSilent || ((skip_local ? 0u : remote_active) | packed[0] | packed[1] | packed[2] | packed[3]) != 0) {
            #pragma unroll
            for (unsigned slot = 0; slot < SLOTS; ++slot) {
                #pragma unroll
                for (unsigned edge = 0; edge < DEGREE; ++edge) {
                    const unsigned partner = slot ^ (moves[edge] / LANES);
                    const unsigned offset = moves[edge] % LANES;
                    const unsigned source = (lane + offset) % LANES;
                    const float weight = edge < SharedEdges
                        ? cached[(slot * SharedEdges + edge) * (BlockWarps * LANES) + threadIdx.x]
                        : w[slot][edge - SharedEdges];
                    if (Exchange && moves[edge] == BRIDGE_MOVE) {
                        const unsigned bits = (lane % BRIDGE_LANE_STRIDE) ? packed[partner] : remote[partner];
                        if (bits & (1u << source)) current[slot] += weight;
                    } else if (offset == 0) {
                        current[slot] = fmaf(weight, spike[partner], current[slot]);
                    } else if (Ballot) {
                        if (packed[partner] & (1u << source)) current[slot] += weight;
                    } else {
                        const float input = __shfl_sync(0xffffffffu, spike[partner], source);
                        current[slot] = fmaf(weight, input, current[slot]);
                    }
                }
            }
        } else if (skip_local && remote_active && !(lane % BRIDGE_LANE_STRIDE)) {
            #pragma unroll
            for (unsigned slot = 0; slot < SLOTS; ++slot) {
                if (remote[slot ^ 1] & (1u << lane))
                    current[slot] += w[slot][BRIDGE_INDEX - SharedEdges];
            }
        }
        #pragma unroll
        for (unsigned slot = 0; slot < SLOTS; ++slot) {
            const float updated = fmaf(LEAK, voltage[slot], current[slot]);
            const bool fired = updated >= THRESHOLD;
            voltage[slot] = updated - fired;
            spike[slot] = fired;
            count[slot] += fired;
        }
    }
    #pragma unroll
    for (unsigned slot = 0; slot < SLOTS; ++slot) {
        const unsigned node = group * NODES + slot * LANES + lane;
        result[2ull * node] = __float_as_uint(voltage[slot]);
        result[2ull * node + 1] = count[slot];
    }
    if (TraceSm && lane == 0) {
        unsigned sm;
        asm("mov.u32 %0, %%smid;" : "=r"(sm));
        result[2ull * groups * NODES + group] = sm;
    }
}

#ifndef BUILD_SCALE_RESIDENT
#define WARP_ENTRY(NAME, BALLOT, SKIP) \
extern "C" __global__ void NAME(const float* weights, unsigned* result, \
                              unsigned groups, unsigned ticks, unsigned stimulus) { \
    run_warp<BALLOT, SKIP>(weights, result, groups, ticks, stimulus); \
}

WARP_ENTRY(warp_shuffle, false, false)
WARP_ENTRY(warp_ballot, true, false)
WARP_ENTRY(warp_ballot_skip, true, true)

extern "C" __global__ void warp_trace(const float* weights, unsigned* result,
                                      unsigned groups, unsigned ticks, unsigned stimulus) {
    run_warp<true, true, true>(weights, result, groups, ticks, stimulus);
}

#define SHARED_ENTRY(NAME, MODE) \
extern "C" __global__ void NAME(const float* weights, unsigned* result, unsigned groups, unsigned ticks, unsigned stimulus) { \
    run_warp<true, true, false, MODE>(weights, result, groups, ticks, stimulus); \
}
SHARED_ENTRY(shared_scalar, Scalar)
SHARED_ENTRY(shared_coalesced, Coalesced)
SHARED_ENTRY(shared_local_skip, LocalSkip)
SHARED_ENTRY(shared_local_masked, LocalSkipMasked)
SHARED_ENTRY(shared_self, SelfMasked)
SHARED_ENTRY(shared_scalar_masked, ScalarMasked)



SHARED_ENTRY(shared_tile_masked, TileMasked)
SHARED_ENTRY(shared_tile_self, TileSelf)


#else
#define RESIDENT_ENTRY(W, WE) \
extern "C" __global__ __launch_bounds__(W * LANES) void scale_resident_##W( \
    const float* weights, unsigned* result, unsigned groups, unsigned ticks, unsigned stimulus) { \
    run_warp<true, true, false, LocalSkipMasked, W, WE>(weights, result, groups, ticks, stimulus); \
}
RESIDENT_ENTRY(4, 0)
RESIDENT_ENTRY(8, 0)
RESIDENT_ENTRY(16, 0)
RESIDENT_ENTRY(32, SCALE_SHARED_EDGES)

// Give the scheduler 32 resident warps when the SM has enough shared memory.
#define RESIDENT_DUAL(W) \
extern "C" __global__ __launch_bounds__(W * LANES, 32 / W) void scale_resident_dual_##W( \
    const float* weights, unsigned* result, unsigned groups, unsigned ticks, unsigned stimulus) { \
    run_warp<true, true, false, LocalSkipMasked, W, SCALE_SHARED_EDGES>(weights, result, groups, ticks, stimulus); \
}
RESIDENT_DUAL(4)
RESIDENT_DUAL(8)
RESIDENT_DUAL(16)
RESIDENT_DUAL(32)
#endif

