#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef MIXED_STAGE_MMA
#define MIXED_STAGE_MMA 0
#endif
static_assert(MIXED_STAGE_MMA == 0 || MIXED_STAGE_MMA == 1);
#ifndef MIXED_SPLIT_SUM
#define MIXED_SPLIT_SUM 0
#endif
static_assert(MIXED_SPLIT_SUM == 0 || MIXED_SPLIT_SUM == 1);
#ifndef MIXED_SEPARATE_SPIKES
#define MIXED_SEPARATE_SPIKES 0
#endif
static_assert(MIXED_SEPARATE_SPIKES == 0 || MIXED_SEPARATE_SPIKES == 1);

namespace mixed_warp {

// Lane l owns row l/4 and row l/4+8, columns 2*(l%4) and 2*(l%4)+1.
// The A and B fragments stay loaded for the entire sequence.
struct TensorWeights {
    unsigned a[4];
    unsigned b;
};

__device__ __forceinline__ unsigned half_pair(float lo, float hi) {
    const unsigned low = __half_as_ushort(__float2half_rn(lo));
    const unsigned high = __half_as_ushort(__float2half_rn(hi));
    return low | (high << 16);
}

__device__ __forceinline__ TensorWeights load_tensor(const float* slab, unsigned lane) {
    TensorWeights w;
    const unsigned group = lane / 4, pair = 2 * (lane % 4);
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned offset = (group + (i & 1u) * 8) * 16 + pair + (i / 2) * 8;
        w.a[i] = half_pair(slab[offset], slab[offset + 1]);
    }
    const float* b = slab + 16 * 16;
    w.b = half_pair(b[pair * 8 + group], b[(pair + 1) * 8 + group]);
    return w;
}

template<int Slots>
struct LaneSpikes {
#if MIXED_SEPARATE_SPIKES
    // Each slot already holds its FP16 bit pattern for zero or one. Combining
    // two low halfwords builds an MMA operand without a lane-wide bitset.
    unsigned flags[Slots];
    __device__ __forceinline__ bool get(int s) const { return flags[s] != 0u; }
    __device__ __forceinline__ void set(int s, bool fired) { flags[s] = fired ? 0x3c00u : 0u; }
    __device__ __forceinline__ unsigned pair(int s) const {
        return __byte_perm(flags[s], flags[s + 1], 0x5410);
    }
#else
    unsigned bits;
    __device__ __forceinline__ bool get(int s) const { return (bits >> s) & 1u; }
    __device__ __forceinline__ void set(int s, bool fired) { bits |= unsigned(fired) << s; }
    __device__ __forceinline__ unsigned pair(int s) const {
        const unsigned two = bits >> s;
        return ((two & 1u) ? 0x00003c00u : 0u) | ((two & 2u) ? 0x3c000000u : 0u);
    }
#endif
};

__device__ __forceinline__ unsigned transpose8(unsigned pair) {
    unsigned transposed;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
        : "=r"(transposed) : "r"(pair));
    return transposed;
}

__device__ __forceinline__ void tensor_left(
        const TensorWeights& w, unsigned lo, unsigned hi, float* current) {
    const unsigned col_lo = transpose8(lo), col_hi = transpose8(hi);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(w.a[0]), "r"(w.a[1]), "r"(w.a[2]), "r"(w.a[3]),
          "r"(col_lo), "r"(col_hi));
    current[0] = d0;
    current[1] = d1;
    current[2] = d2;
    current[3] = d3;
}

__device__ __forceinline__ void tensor_right(
        const TensorWeights& w, unsigned lo, unsigned hi, float* current) {
    // With independent products, the second MMA can issue before the first
    // finishes. Four scalar additions then combine the two output fragments.
    float d0 = MIXED_SPLIT_SUM ? 0.f : current[0];
    float d1 = MIXED_SPLIT_SUM ? 0.f : current[1];
    float d2 = MIXED_SPLIT_SUM ? 0.f : current[2];
    float d3 = MIXED_SPLIT_SUM ? 0.f : current[3];
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(lo), "r"(hi), "r"(w.b));
    if constexpr (MIXED_SPLIT_SUM) {
        current[0] += d0;
        current[1] += d1;
        current[2] += d2;
        current[3] += d3;
    } else {
        current[0] = d0;
        current[1] = d1;
        current[2] = d2;
        current[3] = d3;
    }
}

// Module ring: a CUDA destination reads tensor element d0; a tensor
// destination reads its corresponding tensor element or its lane's CUDA cell.
template<int C, int T>
__device__ constexpr int bridge_slot(int slot) {
    if (slot < C) return slot ? slot - 1 : (T ? C + 4 * (T - 1) : C - 1);
    const int element = (slot - C) % 4;
    if (slot >= C + 4) return slot - 4;
    return C ? C - 1 : 4 * (T - 1) + element;
}

} // namespace mixed_warp

template<int C, int T>
__global__ void mixed_warp_kernel(const float* __restrict__ weights,
                                  float* __restrict__ final_v,
                                  uint32_t* __restrict__ final_spikes,
                                  unsigned steps) {
    using namespace mixed_warp;
    constexpr int slots = C + 4 * T;
    constexpr int cuda_edges = 5;
    constexpr int tensor_weights = 16 * 16 + 8 * 8;
    constexpr int stride = C * cuda_edges * 32 + T * tensor_weights + slots * 32;
    static_assert(C >= 0 && T >= 0 && slots > 0 && slots <= 32);
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const float* slab = weights + size_t(warp) * stride;
    const float* tensors = slab + C * cuda_edges * 32;
    const float* bridges = tensors + T * tensor_weights;
    float local[C ? C : 1][cuda_edges];
    TensorWeights mats[T ? T : 1];
    float bridge[slots];
    float voltage[slots] = {};
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        #pragma unroll
        for (int e = 0; e < cuda_edges; ++e)
            local[c][e] = slab[(c * cuda_edges + e) * 32 + lane];
    }
    #pragma unroll
    for (int m = 0; m < T; ++m) mats[m] = load_tensor(tensors + m * tensor_weights, lane);
    if constexpr (C + T > 1) {
        #pragma unroll
        for (int s = 0; s < slots; ++s) bridge[s] = bridges[s * 32 + lane];
    }

    LaneSpikes<slots> previous{};
    #pragma unroll 1
    for (unsigned tick = 0; tick < steps; ++tick) {
        float current[slots];
        // Issue the tensor chains against the previous state. CUDA synapses
        // and the external drive have no dependence on their results.
        #pragma unroll
        for (int m = 0; m < T; ++m) {
            const int start = C + 4 * m;
            const unsigned lo = previous.pair(start), hi = previous.pair(start + 2);
            tensor_left(mats[m], lo, hi, current + start);
            if constexpr (!MIXED_STAGE_MMA)
                tensor_right(mats[m], lo, hi, current + start);
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const unsigned mask = __ballot_sync(0xffffffffu, previous.get(c));
            float sum = 0.f;
            #pragma unroll
            for (int e = 0; e < cuda_edges; ++e) {
                const unsigned source = lane ^ (1u << e);
                if (mask & (1u << source)) sum += local[c][e];
            }
            current[c] = sum;
        }
        if constexpr (MIXED_STAGE_MMA) {
            #pragma unroll
            for (int m = 0; m < T; ++m) {
                const int start = C + 4 * m;
                tensor_right(mats[m], previous.pair(start), previous.pair(start + 2), current + start);
            }
        }
        const unsigned phase = (lane + warp - tick - (tick >> 5)) & 31u;
        LaneSpikes<slots> next{};
        #pragma unroll
        for (int s = 0; s < slots; ++s) {
            float input = current[s];
            if constexpr (C + T > 1) {
                if (previous.get(bridge_slot<C,T>(s))) input += bridge[s];
            }
            if (phase == ((7u * s) & 31u)) input += 1.125f;
            const float v = fmaf(0.75f, voltage[s], input);
            const bool fired = v >= 1.f;
            voltage[s] = fired ? 0.f : v;
            next.set(s, fired);
        }
        previous = next;
    }

    #pragma unroll
    for (int s = 0; s < slots; ++s) {
        const size_t i = (size_t(warp) * slots + s) * 32 + lane;
        final_v[i] = voltage[s];
        final_spikes[i] = previous.get(s);
    }
}
