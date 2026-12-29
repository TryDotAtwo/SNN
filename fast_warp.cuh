#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef FAST_ALTERNATE_FANIN
#define FAST_ALTERNATE_FANIN 0
#endif
static_assert(FAST_ALTERNATE_FANIN == 0 || FAST_ALTERNATE_FANIN == 1);

namespace fast_warp {

struct RowWeights { unsigned a[4]; };
struct SpikeTile { unsigned b[2]; };

template<int K>
__device__ constexpr bool uses_tap(int tile, int tap) {
    return !FAST_ALTERNATE_FANIN || K == 1 || !(tile & 1) || tap + 1 < K;
}

__device__ __forceinline__ RowWeights load_rows(const float* w, unsigned lane) {
    RowWeights tile;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const unsigned r = lane / 4 + 8 * (p & 1);
        const unsigned k = 2 * (lane & 3) + 8 * (p / 2);
        const unsigned lo = __half_as_ushort(__float2half_rn(w[16 * r + k]));
        const unsigned hi = __half_as_ushort(__float2half_rn(w[16 * r + k + 1]));
        tile.a[p] = lo | (hi << 16);
    }
    return tile;
}

__device__ __forceinline__ void add_synapses(float (&curr)[4], const RowWeights& w,
                                              const SpikeTile& s) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(curr[0]), "=f"(curr[1]), "=f"(curr[2]), "=f"(curr[3])
        : "r"(w.a[0]), "r"(w.a[1]), "r"(w.a[2]), "r"(w.a[3]),
          "r"(s.b[0]), "r"(s.b[1]), "f"(curr[0]), "f"(curr[1]), "f"(curr[2]), "f"(curr[3]));
}

__device__ __forceinline__ bool previous_spike(const SpikeTile& s, int d) {
    return (s.b[d / 2] & ((d & 1) ? 0x3c000000u : 0x00003c00u)) != 0;
}

} // namespace fast_warp

// Full warps only. Each lane owns four cells in each 16-by-8 tile m.
// The register layout itself wires source neurons to destination neurons:
// B[k,c] = S[8*(k/8)+c, k%8]. Thus every target column receives spikes
// from all eight source columns without an explicit warp permutation.
template<int T, int K, int Model>
__device__ __forceinline__ void fast_warp_float(const float* __restrict__ weights,
                                                float* __restrict__ final_v,
                                                uint32_t* __restrict__ final_spikes,
                                                unsigned steps) {
    using namespace fast_warp;
    static_assert(T >= 1 && K >= 1 && K <= T);
    static_assert(Model >= 0 && Model <= 2);
    constexpr int cells = 128 * T;
    constexpr int edge_weights = T * K * 256;
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const float* slab = weights + size_t(warp) * (edge_weights + cells);
    RowWeights rows[T][K];
    float bias[T][4], voltage[T][4] = {};
    float current[Model >= 1 ? T : 1][4] = {};
    float adaptation[Model == 2 ? T : 1][4] = {};
    SpikeTile spikes[T] = {};
    #pragma unroll
    for (int m = 0; m < T; ++m) {
        #pragma unroll
        for (int tap = 0; tap < K; ++tap) {
            if (uses_tap<K>(m, tap))
                rows[m][tap] = load_rows(slab + (m * K + tap) * 256, lane);
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            bias[m][d] = slab[edge_weights + (4 * m + d) * 32 + lane];
    }

    #pragma unroll 1
    for (unsigned t = 0; t < steps; ++t) {
        float drive[T][4];
        #pragma unroll
        for (int m = 0; m < T; ++m) {
            #pragma unroll
            for (int d = 0; d < 4; ++d) drive[m][d] = bias[m][d];
        }
        // Interleave independent target tiles around the K accumulation chains.
        #pragma unroll
        for (int tap = 0; tap < K; ++tap) {
            #pragma unroll
            for (int m = 0; m < T; ++m) {
                if (uses_tap<K>(m, tap))
                    add_synapses(drive[m], rows[m][tap], spikes[(m + tap + 1) % T]);
            }
        }
        #pragma unroll
        for (int m = 0; m < T; ++m) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                bool fire[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int d = 2 * p + j;
                    float input = drive[m][d];
                    if constexpr (Model >= 1) {
                        current[m][d] = 0.5f * (current[m][d] + input);
                        input = current[m][d];
                    }
                    float threshold = 1.f;
                    if constexpr (Model == 2) {
                        const float jump = previous_spike(spikes[m], d) ? 0.125f : 0.f;
                        adaptation[m][d] = fmaf(0.75f, adaptation[m][d], jump);
                        threshold += adaptation[m][d];
                    }
                    const float v = fmaf(0.75f, voltage[m][d], input);
                    fire[j] = v >= threshold;
                    voltage[m][d] = fire[j] ? 0.f : v;
                }
                spikes[m].b[p] = (fire[0] ? 0x00003c00u : 0u) |
                                 (fire[1] ? 0x3c000000u : 0u);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < T; ++m) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const size_t i = size_t(warp) * cells + (4 * m + d) * 32 + lane;
            final_v[i] = voltage[m][d];
            final_spikes[i] = previous_spike(spikes[m], d);
        }
    }
}

#include "fast_warp_half.cuh"

template<int T, int K, int Model>
__global__ void fast_warp_kernel(const float* __restrict__ weights,
                                 float* __restrict__ final_v,
                                 uint32_t* __restrict__ final_spikes,
                                 unsigned steps) {
    static_assert(Model >= 0 && Model <= 5);
    if constexpr (Model >= 3) fast_warp_half<T, K, Model - 3>(weights, final_v, final_spikes, steps);
    else fast_warp_float<T, K, Model>(weights, final_v, final_spikes, steps);
}
