#pragma once

#include <cstring>
#include "hybrid_ring.cuh"
#include "hybrid_relay.cuh"
#ifndef FAST_LIF_LEAK
#define FAST_LIF_LEAK 0.75f
#endif
#ifndef FAST_FMA_RESET
#define FAST_FMA_RESET 2
#endif
// 0 = bit mask, 1 = arithmetic reset, 2 = arithmetic for filtered LIF.
static_assert(FAST_FMA_RESET >= 0 && FAST_FMA_RESET <= 2);
#ifndef FAST_ADAPT_CURRENT
#define FAST_ADAPT_CURRENT 0
#endif
static_assert(FAST_ADAPT_CURRENT == 0 || FAST_ADAPT_CURRENT == 1);
#ifndef FAST_TICK_UNROLL
#define FAST_TICK_UNROLL 1
#endif
static_assert(FAST_TICK_UNROLL == 1 || FAST_TICK_UNROLL == 2 || FAST_TICK_UNROLL == 4 || FAST_TICK_UNROLL == 8);
#ifndef HYBRID_SHARED_CUDA_EDGES
#define HYBRID_SHARED_CUDA_EDGES 0
#endif
#ifndef HYBRID_SHARED_TENSOR_WORDS
#define HYBRID_SHARED_TENSOR_WORDS 0
#endif
#ifndef HYBRID_RING_SHARED_TENSOR_WORDS
#define HYBRID_RING_SHARED_TENSOR_WORDS HYBRID_SHARED_TENSOR_WORDS
#endif
#ifndef HYBRID_RING_WEIGHT
#define HYBRID_RING_WEIGHT 0.5f
#endif
#ifndef HYBRID_BLOCK_STRIDED
#define HYBRID_BLOCK_STRIDED 0
#endif
static_assert(HYBRID_SHARED_CUDA_EDGES >= 0);
static_assert(HYBRID_SHARED_TENSOR_WORDS >= 0 && HYBRID_SHARED_TENSOR_WORDS <= 4);
static_assert(HYBRID_RING_SHARED_TENSOR_WORDS >= 0 && HYBRID_RING_SHARED_TENSOR_WORDS <= 4);
static_assert(HYBRID_RING_WEIGHT != 0.f);
static_assert(HYBRID_BLOCK_STRIDED == 0 || HYBRID_BLOCK_STRIDED == 1);

namespace fast_warp {

__host__ __device__ constexpr int hybrid_cached_edges(int edges) {
    return edges < HYBRID_SHARED_CUDA_EDGES ? edges : HYBRID_SHARED_CUDA_EDGES;
}
__host__ __device__ constexpr int cta_edge_words(int c, int e) {
    const int available = ((c + 1) / 2) * e;
    return available < HYBRID_CTA_SHARED_EDGE_WORDS ? available : HYBRID_CTA_SHARED_EDGE_WORDS;
}

__host__ __device__ constexpr int relay_edge_words(int c, int e) {
    const int available = ((c + 1) / 2) * e;
    return available < HYBRID_RELAY_SHARED_EDGE_WORDS ? available : HYBRID_RELAY_SHARED_EDGE_WORDS;
}

// Launch/occupancy contract for the K=1, basic LIF hybrid benchmark.
__host__ __device__ constexpr size_t hybrid_shared_bytes(int t, int c, int e, int block_threads) {
    return sizeof(unsigned) * size_t(block_threads) *
           (t * HYBRID_SHARED_TENSOR_WORDS + ((c + 1) / 2) * hybrid_cached_edges(e));
}

__host__ __device__ constexpr size_t ring_shared_bytes(int t, int c, int e, int block_threads,
                                                       int route = 2) {
    if (route == 12) {
        const int compute = block_threads - 32;
        const int words = t * HYBRID_RELAY_SHARED_TENSOR_WORDS + relay_edge_words(c, e);
        return sizeof(unsigned) * (size_t(compute) * words + compute / 32 + 2);
    }
    if (route >= 9) return sizeof(unsigned) *
        (block_threads / 32 + size_t(block_threads) * (route >= 10 ? cta_edge_words(c, e) : 0));
    const int ports = route == 8 ? 0 : 1 + (route <= 4 && HYBRID_RING_PAIRED_PORTS);
    return sizeof(unsigned) * (size_t(block_threads) *
           (t * HYBRID_RING_SHARED_TENSOR_WORDS + ((c + 1) / 2) * hybrid_cached_edges(e)) +
           (block_threads / 32) * ports);
}

__device__ __forceinline__ __half2 unpack_half2(unsigned raw) {
    __half2 result;
    memcpy(&result, &raw, sizeof(result));
    return result;
}

__device__ __forceinline__ unsigned pack_half2(__half2 value) {
    unsigned result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

__device__ __forceinline__ void add_half_synapses(SpikeTile& sums,
                                                  const RowWeights& weights,
                                                  const SpikeTile& spikes) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(sums.b[0]), "+r"(sums.b[1])
        : "r"(weights.a[0]), "r"(weights.a[1]), "r"(weights.a[2]), "r"(weights.a[3]),
          "r"(spikes.b[0]), "r"(spikes.b[1]));
}

// Extra groups 2*g and 2*g+1 use the low and high halves of one register.
// Tensor inputs in the same lane already use this layout. For small tiles only,
// further distinct inputs come from another lane using one XOR permutation.
template<int T>
__device__ __forceinline__ unsigned extra_source(const SpikeTile (&spikes)[T], int g, int e) {
    const int pair = (g + e) % (2 * T);
    unsigned raw = spikes[pair / 2].b[pair % 2];
    if ((e / (2 * T)) & 1) raw = __byte_perm(raw, 0, 0x1032);
    if (e >= 4 * T) raw = __shfl_xor_sync(0xffffffffu, raw, e / (4 * T));
    return raw;
}

template<int C>
__device__ __forceinline__ __half2 extra_weights(const float* lo, int group, int stride) {
    return __floats2half2_rn(*lo, group + 1 < C ? lo[stride] : 0.f);
}

}  // namespace fast_warp

template<int T, int K, int Model, int C = 0, int E = 0, int Route = 0, bool Trace = false>
__device__ __forceinline__ void fast_warp_half(const float* __restrict__ weights,
                                              float* __restrict__ final_v,
                                              uint32_t* __restrict__ final_spikes,
                                              unsigned steps, RingTraceSample* trace = nullptr,
                                              uint32_t* global_boxes = nullptr,
                                              CtaRingTraceSample* remote_trace = nullptr) {
    using namespace fast_warp;
    static_assert(C >= 0 && C <= 4 * T);
    static_assert(C == 0 || (K == 1 && Model == 0 && E > 0 && E <= 128 * T));
    static_assert(Route == 0 || ((Route >= 1 && Route <= 12) && C >= 2 && K == 1 && Model == 0));
    static_assert(!Trace || (Route >= 1 && Route <= 5) || Route >= 9);
    constexpr int tensor_cells = 128 * T;
    constexpr int cells = tensor_cells + C * 32;
    constexpr int pairs = (C + 1) / 2;
    constexpr int tensor_cached = Route == 12 ? HYBRID_RELAY_SHARED_TENSOR_WORDS :
        (K == 1 && Model == 0 && Route < 9 ?
            (Route ? HYBRID_RING_SHARED_TENSOR_WORDS : HYBRID_SHARED_TENSOR_WORDS) : 0);
    constexpr int edges_cached = Route >= 9 ? 0 : hybrid_cached_edges(E);
    constexpr int tensor_cache_words = T * tensor_cached;
    constexpr int matrix_weights = T * K * 256;
    const unsigned lane = threadIdx.x % 32;
    const unsigned compute_threads = blockDim.x - (Route == 12 ? 32 : 0);
    const unsigned warp = (blockIdx.x * compute_threads + threadIdx.x) / 32;
    const float* slab = weights + size_t(warp) * (matrix_weights + tensor_cells + C * (E + 2) * 32);
    const float* bias_slab = slab + matrix_weights;
    // Warp-major addressing gives every packed word a constant byte offset
    // from the warp base. Both layouts give each lane its own bank and cell.
    extern __shared__ unsigned hybrid_weight_cache[];
    constexpr int cached_extra_words = Route == 12 ? relay_edge_words(C, E) :
                                      (Route >= 10 ? cta_edge_words(C, E) : pairs * edges_cached);
    constexpr int words = tensor_cache_words + cached_extra_words;
    const unsigned shared_stride = HYBRID_BLOCK_STRIDED ? compute_threads : 32u;
    unsigned* const boxes = hybrid_weight_cache + words * compute_threads;
    unsigned* const inbox = boxes + compute_threads / 32;
    volatile unsigned* shared = hybrid_weight_cache +
        (HYBRID_BLOCK_STRIDED ? threadIdx.x : (threadIdx.x / 32) * (words * 32) + lane);
    RowWeights rows[T][K];
    SpikeTile bias[T], spikes[T] = {};
    __half2 voltage[T][2], current[Model >= 1 ? T : 1][2], adaptation[Model == 2 ? T : 1][2];
    __half2 extra_w[pairs ? pairs : 1][E ? E : 1], extra_bias[pairs ? pairs : 1];
    __half2 extra_return[pairs ? pairs : 1], extra_v[pairs ? pairs : 1], extra_spikes[pairs ? pairs : 1];
    if constexpr (C > 0) {
        const float* incoming = bias_slab + tensor_cells;
        const float* bias0 = incoming + C * E * 32;
        const float* returns = bias0 + C * 32;
        #pragma unroll
        for (int g = 0; g < pairs; ++g) {
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                const __half2 w = extra_weights<C>(incoming + (2 * g * E + e) * 32 + lane, 2 * g, E * 32);
                const int index = Route >= 10 ? g * E + e : g * edges_cached + e;
                if (Route >= 10 ? index < cached_extra_words : e < edges_cached)
                    shared[(tensor_cache_words + index) * shared_stride] = pack_half2(w);
                else extra_w[g][e] = w;
            }
            extra_bias[g] = extra_weights<C>(bias0 + 2 * g * 32 + lane, 2 * g, 32);
            extra_return[g] = extra_weights<C>(returns + 2 * g * 32 + lane, 2 * g, 32);
            extra_v[g] = extra_spikes[g] = __float2half2_rn(0.f);
        }
    }

    #pragma unroll
    for (int m = 0; m < T; ++m) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            if (uses_tap<K>(m, k)) {
                rows[m][k] = load_rows(slab + (m * K + k) * 256, lane);
                #pragma unroll
                for (int p = 0; p < tensor_cached; ++p)
                    shared[(m * tensor_cached + p) * shared_stride] = rows[m][k].a[p];
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = (4 * m + 2 * p) * 32 + lane;
            bias[m].b[p] = pack_half2(__floats2half2_rn(bias_slab[i], bias_slab[i + 32]));
            voltage[m][p] = __float2half2_rn(0.f);
            if constexpr (Model >= 1) current[m][p] = __float2half2_rn(0.f);
            if constexpr (Model == 2) adaptation[m][p] = __float2half2_rn(0.f);
        }
    }
    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);
    const __half2 one = __float2half2_rn(1.f);
    RingReader ring{};
    bool source_fired = false;
    if constexpr (Route != 0 && Route != 8)
        ring = ring_init<Route>(boxes);
    constexpr int tick_unroll = Route == 12 ? HYBRID_RELAY_TICK_UNROLL : Route >= 10 ? HYBRID_CTA_TICK_UNROLL
                                           : (Route == 9 ? 2 : (K <= 2 ? FAST_TICK_UNROLL : 1));
    #pragma unroll tick_unroll
    for (unsigned tick = 0; tick < steps; ++tick) {
        unsigned prev_mask = 0, next_mask = 0;
        unsigned native_pair = 0;
        RingTraceSample* sample = nullptr;
        CtaRingTraceSample* remote_sample = nullptr;
        if constexpr (Trace) sample = trace + size_t(tick) * (gridDim.x * (compute_threads / 32)) + warp;
        if constexpr (Trace && Route >= 10)
            remote_sample = remote_trace + size_t(tick) * gridDim.x + blockIdx.x;
        if constexpr (Route >= 5 && Route <= 8) {
            native_pair = ring_native<Route, Trace>(ring, tick, source_fired, lane, sample);
        } else if constexpr (Route != 0) {
            const unsigned mask = __ballot_sync(0xffffffffu, (pack_half2(extra_spikes[0]) & 0xffffu) != 0);
            unsigned upper_lanes = 0;
            uint64_t before = 0;
            if constexpr (Route == 12 && Trace) {
                if (threadIdx.x == 0) before = cta_ring_time();
            }
            if constexpr (Route == 10 || Route == 11)
                upper_lanes = cta_exchange<Route,Trace>(global_boxes, tick, mask & 0xffffu, remote_sample);
            if constexpr (Route == 12 && HYBRID_RELAY_FUSE_INBOX && !Trace) {
                relay_collect(ring, inbox, mask, lane, prev_mask, next_mask);
            } else {
                ring_exchange<Route, Trace>(ring, tick, mask, lane, sample, prev_mask, next_mask);
                if constexpr (Route == 12) {
                    if (threadIdx.x < 32)
                        upper_lanes = relay_sample<Trace>(inbox, tick, mask, remote_sample, before);
                }
            }
            if constexpr (Route >= 10) prev_mask |= upper_lanes;
        }
        SpikeTile drive[T];
        #pragma unroll
        for (int m = 0; m < T; ++m) drive[m] = bias[m];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            #pragma unroll
            for (int m = 0; m < T; ++m) {
                if (uses_tap<K>(m, k)) {
                    RowWeights w = rows[m][k];
                    #pragma unroll
                    for (int p = 0; p < tensor_cached; ++p)
                        w.a[p] = shared[(m * tensor_cached + p) * shared_stride];
                    add_half_synapses(drive[m], w, spikes[(m + k + 1) % T]);
                }
            }
        }
        #pragma unroll
        for (int order = 0; order < pairs; ++order) {
            // Route 4 uses independent pairs first, keeping the sampled raw
            // mailbox words until the receiving pair needs its inputs.
            constexpr bool receiver_last = Route == 4 || Route == 5 || Route == 8 ||
                                           (Route == 12 ? HYBRID_RELAY_RECEIVER_LAST :
                                                          (Route >= 10 && HYBRID_CTA_RECEIVER_LAST));
            const int g = receiver_last ? (order + 1 == pairs ? 0 : order + 1) : order;
            // Deliver the previous CUDA spike before overwriting it. Tensor
            // spike registers remain unchanged until all CUDA cells finish.
            const __half2 dst = unpack_half2(drive[g / 2].b[g % 2]);
            __half2 sum = extra_bias[g];
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                const int index = Route >= 10 ? g * E + e : g * edges_cached + e;
                const __half2 w = (Route >= 10 ? index < cached_extra_words : e < edges_cached)
                    ? unpack_half2(shared[(tensor_cache_words + index) * shared_stride])
                    : extra_w[g][e];
                sum = __hfma2(w, unpack_half2(extra_source<T>(spikes, g, e)), sum);
            }
            if constexpr (Route == 5 || Route == 8) {
                if (g == 0) {
                    const unsigned keep = lane < 16 ? 0x00010001u : 0u;
                    const unsigned bits = (native_pair >> (lane & 15)) & keep;
                    const unsigned weight = __half_as_ushort(__float2half_rn(HYBRID_RING_WEIGHT));
                    sum = __hadd2(sum, unpack_half2(bits * weight));
                }
            } else if constexpr ((Route > 0 && Route <= 4) || Route >= 9) {
                if (g == 0) {
                    if constexpr (Route == 4) {
                        const unsigned both = ring_masks(lane, prev_mask, next_mask);
                        prev_mask = both & 0xffffu;
                        next_mask = both >> 16;
                    }
                    const unsigned weight = __half_as_ushort(__float2half_rn(HYBRID_RING_WEIGHT));
                    const unsigned bit = 1u << lane;
                    const unsigned pair = ((prev_mask & bit) ? weight : 0u) |
                                          ((next_mask & bit) ? weight << 16 : 0u);
                    sum = __hadd2(sum, unpack_half2(pair));
                }
            }
            const __half2 ret = __hfma2(extra_return[g], extra_spikes[g], dst);
            if (2 * g + 1 < C) drive[g / 2].b[g % 2] = pack_half2(ret);
            else drive[g / 2].b[g % 2] = pack_half2(__halves2half2(__low2half(ret), __high2half(dst)));
            const __half2 v = __hfma2(leak, extra_v[g], sum);
            const unsigned fired = __hge2_mask(v, one);
            if constexpr (Route >= 5 && Route <= 8) {
                if (g == 0) source_fired = (fired & 0x8000u) != 0;
            }
            extra_v[g] = unpack_half2(pack_half2(v) & ~fired);
            extra_spikes[g] = unpack_half2(pack_half2(one) & fired);
            if constexpr (Trace) {
                if (g == 0 && lane == 0) {
                    volatile RingTraceSample* observed = sample;
                    observed->applied_pair_lane0 = pack_half2(extra_v[g]);
                    observed->after_apply = ring_clock();
                }
                if constexpr (Route >= 10) {
                    if (g == 0 && threadIdx.x == 16) {
                        volatile CtaRingTraceSample* observed = remote_sample;
                        observed->applied_pair_lane16 = pack_half2(extra_v[g]);
                        observed->after_apply = cta_ring_time();
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < T; ++m) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                __half2 input = unpack_half2(drive[m].b[p]);
                if constexpr (Model >= 1) {
                    current[m][p] = __hmul2(__float2half2_rn(0.5f), __hadd2(current[m][p], input));
                    input = current[m][p];
                }
                __half2 threshold = one;
                if constexpr (Model == 2) {
                    const __half2 jump = __hmul2(__float2half2_rn(0.125f), unpack_half2(spikes[m].b[p]));
                    adaptation[m][p] = __hfma2(__float2half2_rn(0.75f), adaptation[m][p], jump);
                    threshold = __hadd2(one, adaptation[m][p]);
                    if constexpr (FAST_ADAPT_CURRENT)
                        input = __hfma2(__float2half2_rn(-0.25f), adaptation[m][p], input);
                }
                const __half2 v = __hfma2(leak, voltage[m][p], input);
                if constexpr (Route >= 9 || FAST_FMA_RESET == 1 || (FAST_FMA_RESET == 2 && Model == 1)) {
                    // The compare returns two numeric 0/1 spikes. v - fired*v
                    // performs a hard reset and keeps the pair ready for MMA.
                    const __half2 fired = __hge2(v, threshold);
                    voltage[m][p] = __hfma2(__hneg2(v), fired, v);
                    spikes[m].b[p] = pack_half2(fired);
                } else {
                    const unsigned fired = __hge2_mask(v, threshold);
                    voltage[m][p] = unpack_half2(pack_half2(v) & ~fired);
                    spikes[m].b[p] = pack_half2(one) & fired;
                }
            }
        }
    }
    if constexpr (Route == 12) {
        if (threadIdx.x == 0) relay_finish(inbox);
    }
    #pragma unroll
    for (int m = 0; m < T; ++m) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const size_t i = size_t(warp) * cells + (4 * m + 2 * p) * 32 + lane;
            const float2 v = __half22float2(voltage[m][p]);
            final_v[i] = v.x;
            final_v[i + 32] = v.y;
            final_spikes[i] = previous_spike(spikes[m], 2 * p);
            final_spikes[i + 32] = previous_spike(spikes[m], 2 * p + 1);
        }
    }
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const size_t i = size_t(warp) * cells + tensor_cells + c * 32 + lane;
        const float2 v = __half22float2(extra_v[c / 2]);
        final_v[i] = (c & 1) ? v.y : v.x;
        final_spikes[i] = ((pack_half2(extra_spikes[c / 2]) >> (16 * (c & 1))) & 0xffffu) != 0u;
    }
}

template<int T, int C, int E>
__global__ void hybrid_add_kernel(const float* __restrict__ weights, float* __restrict__ final_v,
                                  uint32_t* __restrict__ final_spikes, unsigned steps) {
    fast_warp_half<T, 1, 0, C, E>(weights, final_v, final_spikes, steps);
}

// Launch full warps with ring_shared_bytes(...) bytes. Route 1 deduplicates
// self publications, Route 2 deduplicates CTA-neighbor publications, and
// Routes 3 and 4 sample the latest CTA-neighbor mask each tick. Route 4
// schedules independent CUDA pairs ahead of the receiver. Tagged modes and
// traces accept at most 65,535 steps; latest-value inference is untagged.
// Route 5 combines both port reads into one LDS. Route 6 only publishes, 7
// also reads both neighbors, and 8 applies this warp's own mask locally.
template<int Route, int T = 12, int C = 14, int E = 2>
__global__ void ring_kernel(const float* __restrict__ weights, float* __restrict__ final_v,
                            uint32_t* __restrict__ final_spikes, unsigned steps) {
    static_assert(Route >= 1 && Route <= 9);
    fast_warp_half<T, 1, 0, C, E, Route>(weights, final_v, final_spikes, steps);
}

template<int Route, int T = 12, int C = 14, int E = 2>
__global__ void ring_trace_kernel(const float* __restrict__ weights, float* __restrict__ final_v,
                                  uint32_t* __restrict__ final_spikes, unsigned steps,
                                  RingTraceSample* __restrict__ trace) {
    static_assert((Route >= 1 && Route <= 5) || Route == 9);
    fast_warp_half<T, 1, 0, C, E, Route, true>(weights, final_v, final_spikes, steps, trace);
}

template<int Route, int T, int C, int E, bool Trace>
__device__ __forceinline__ void global_ring_run(const float* weights, float* final_v,
                                               uint32_t* final_spikes, unsigned steps,
                                               uint32_t* boxes, RingTraceSample* local,
                                               CtaRingTraceSample* remote) {
    static_assert(Route >= 10 && Route <= 12);
    if constexpr (Route == 12) {
        const unsigned compute_threads = blockDim.x - 32;
        const unsigned compute_warps = compute_threads / 32;
        constexpr unsigned words = T * HYBRID_RELAY_SHARED_TENSOR_WORDS + fast_warp::relay_edge_words(C, E);
        extern __shared__ unsigned hybrid_weight_cache[];
        unsigned* const shared_boxes = hybrid_weight_cache + words * compute_threads;
        if (threadIdx.x < compute_warps + 2)
            fast_warp::ring_store(fast_warp::shared_address(shared_boxes + threadIdx.x), 0u);
        __syncthreads();
        if (threadIdx.x >= compute_threads) {
            if (threadIdx.x == compute_threads) fast_warp::serve_relay(shared_boxes, compute_warps, boxes);
            return;
        }
    }
    fast_warp_half<T,1,0,C,E,Route,Trace>(weights, final_v, final_spikes, steps, local, boxes, remote);
}

template<int Route, int T = 12, int C = 14, int E = 2>
__global__ void global_ring_kernel(const float* __restrict__ weights, float* __restrict__ final_v,
                                   uint32_t* __restrict__ final_spikes, unsigned steps,
                                   uint32_t* global_boxes) {
    global_ring_run<Route,T,C,E,false>(weights, final_v, final_spikes, steps, global_boxes, nullptr, nullptr);
}

template<int Route, int T = 12, int C = 14, int E = 2>
__global__ void global_ring_trace_kernel(const float* __restrict__ weights, float* __restrict__ final_v,
                                         uint32_t* __restrict__ final_spikes, unsigned steps,
                                         uint32_t* global_boxes, RingTraceSample* local,
                                         CtaRingTraceSample* remote) {
    global_ring_run<Route,T,C,E,true>(weights, final_v, final_spikes, steps, global_boxes, local, remote);
}

