// A slot pair contributes only its even lanes to other warps. Interleave those
// two 16-bit masks into one word while preserving the original lane positions.
namespace compact_block {
constexpr unsigned PAIRS = SLOTS / PEER_SLOTS;
constexpr unsigned EVEN_LANES = 0x55555555u;
static_assert(SLOTS == 4 && PEER_SLOTS == 2 && LANES == 32, "packed bridge layout");
static_assert(BRIDGE_MOVE == LANES && BRIDGE_LANE_STRIDE == 2, "same-lane paired slots");

enum class Route { Peer, Self, Independent };

template<unsigned W, Route route>
__device__ __forceinline__ void run(const float* __restrict__ weights,
                                    unsigned* __restrict__ result,
                                    unsigned groups, unsigned ticks, unsigned stimulus) {
    constexpr unsigned threads = LANES * W;
    constexpr unsigned shared_edges = SCALE_SHARED_EDGES;
    static_assert(shared_edges <= BRIDGE_INDEX && shared_edges < DEGREE, "bridge in register weights");
    constexpr unsigned dims = W == 32 ? 5 : W == 16 ? 4 : W == 8 ? 3 : 2;
    static_assert((1u << dims) == W, "expected a supported power-of-two block");
    extern __shared__ unsigned compact_memory[];
    unsigned* pages = compact_memory;
    // The Rust launcher allocates two exchange pages, then the weight planes.
    volatile float* shared_weights = reinterpret_cast<float*>(pages + 2 * W * PAIRS);
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid / LANES;
    const unsigned lane = tid % LANES;
    const unsigned group = blockIdx.x * W + warp;
    // The normal entry point requires complete components, including the last one.
    if (blockIdx.x * W >= groups) return;
    constexpr unsigned moves[] = { /*MOVES*/ };
    float private_weights[SLOTS][DEGREE - shared_edges];
    float voltage[SLOTS] = {};
    unsigned counts[SLOTS] = {};
    unsigned last_spikes = 0;
    #pragma unroll
    for (unsigned s = 0; s < SLOTS; ++s) {
        #pragma unroll
        for (unsigned e = 0; e < DEGREE; ++e) {
            const unsigned long long row = static_cast<unsigned long long>(group) * DEGREE + e;
            const float w = weights[row * NODES + s * LANES + lane];
            if (e < shared_edges) shared_weights[(s * shared_edges + e) * threads + tid] = w;
            else private_weights[s][e - shared_edges] = w;
        }
    }
    unsigned peer[PAIRS];
    #pragma unroll
    for (unsigned p = 0; p < PAIRS; ++p) {
        const unsigned bridge_index = p * (LANES / BRIDGE_LANE_STRIDE) + lane / BRIDGE_LANE_STRIDE;
        // All launches contain whole blocks, so groups % W is zero. Using this
        // dynamic mask keeps the self control on the same indexed shared-load
        // path as Peer (the statically folded self gather spills on SM86).
        const unsigned dimension_mask = route == Route::Self ? groups % W : ~0u;
        peer[p] = warp ^ ((1u << (bridge_index * dims / LANES)) & dimension_mask);
    }
    for (unsigned tick = 0; tick < ticks; ++tick) {
        unsigned masks[SLOTS];
        #pragma unroll
        for (unsigned s = 0; s < SLOTS; ++s)
            masks[s] = __ballot_sync(0xffffffffu, (last_spikes & (1u << s)) != 0);

        unsigned incoming[PAIRS] = {};
        if (route != Route::Independent) {
            unsigned* page = pages + (tick & 1u) * W * PAIRS;
            if (lane == 0) {
                #pragma unroll
                for (unsigned p = 0; p < PAIRS; ++p) {
                    page[warp * PAIRS + p] =
                        (masks[2*p] & EVEN_LANES) | ((masks[2*p+1] & EVEN_LANES) << 1);
                }
            }
            __syncthreads();

            #pragma unroll
            for (unsigned p = 0; p < PAIRS; ++p)
                incoming[p] = page[peer[p] * PAIRS + p] >> (lane & ~1u);
        }

        const bool active = (masks[0] | masks[1] | masks[2] | masks[3]) != 0;
        last_spikes = 0;
        #pragma unroll
        for (unsigned s = 0; s < SLOTS; ++s) {
            const unsigned node = group * NODES + s * LANES + lane;
            unsigned h = (node + 1u) * NODE_HASH ^ (tick + 1u) * TICK_HASH;
            h = (h ^ (h >> MIX_SHIFT)) * MIX_HASH;
            float current = ((h ^ (h >> FINAL_SHIFT)) % STIMULUS_LEVELS < stimulus) ? PULSE : 0.0f;
            const unsigned partner = s ^ (BRIDGE_MOVE / LANES);
            const bool bridge_spike = (route == Route::Independent || lane % BRIDGE_LANE_STRIDE) ?
                ((masks[partner] >> lane) & 1u) :
                ((incoming[s / PEER_SLOTS] >> (partner % PEER_SLOTS)) & 1u);
            if (active) {
                #pragma unroll
                for (unsigned e = 0; e < DEGREE; ++e) {
                    const unsigned source_slot = s ^ (moves[e] / LANES);
                    const unsigned source_lane = (lane + moves[e]) % LANES;
                    const bool input = e == BRIDGE_INDEX ? bridge_spike :
                        ((masks[source_slot] >> source_lane) & 1u);
                    if (input) {
                        if (e < shared_edges) current += shared_weights[(s * shared_edges + e) * threads + tid];
                        else current += private_weights[s][e - shared_edges];
                    }
                }
            } else if (bridge_spike) {
                current += private_weights[s][BRIDGE_INDEX - shared_edges];
            }
            const float u = fmaf(LEAK, voltage[s], current);
            const bool fired = u >= THRESHOLD;
            voltage[s] = u - fired;
            counts[s] += fired;
            last_spikes |= static_cast<unsigned>(fired) << s;
        }
    }
    #pragma unroll
    for (unsigned s = 0; s < SLOTS; ++s) {
        const unsigned long long node = static_cast<unsigned long long>(group) * NODES + s * LANES + lane;
        result[2 * node] = __float_as_uint(voltage[s]);
        result[2 * node + 1] = counts[s];
    }
}
} // namespace compact_block

#define COMPACT_ENTRY(NAME, W, ROUTE) \
extern "C" __global__ __launch_bounds__(W * LANES) void NAME##_##W( \
    const float* weights, unsigned* result, unsigned groups, unsigned ticks, unsigned stimulus) { \
    compact_block::run<W, compact_block::Route::ROUTE>(weights, result, groups, ticks, stimulus); \
}
#define COMPACT_GROUP(W) \
    COMPACT_ENTRY(scale_compact, W, Peer) \
    COMPACT_ENTRY(scale_compact_self, W, Self) \
    COMPACT_ENTRY(scale_compact_independent, W, Independent)
COMPACT_GROUP(4)
COMPACT_GROUP(8)
COMPACT_GROUP(16)
COMPACT_GROUP(32)
#undef COMPACT_GROUP
#undef COMPACT_ENTRY

