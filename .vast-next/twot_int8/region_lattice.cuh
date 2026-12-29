#pragma once

namespace region_lattice {
using fast_warp::RowWeights;
using fast_warp::SpikeTile;
using fast_warp::pack_half2;
using fast_warp::unpack_half2;

// INT8 B numbers consecutive K positions in each lane. FP16 B instead holds
// two pairs separated by 8. Relabel the K columns of A once at kernel entry.
template<bool Negative>
__device__ __forceinline__ RowWeights load(const float* weights, const float* bias, unsigned lane) {
    RowWeights out{};
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = lane / 4 + 8 * p;
        unsigned bytes = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = 2 * (lane & 3) + (i & 1) + 8 * (i >> 1);
            const float scaled = weights[r * 16 + k] * 64.f;
            const int value = __float2int_rn(scaled);
            if (!(scaled == float(value) && value >= -8 && value <= 8)) asm volatile("trap;");
            bytes |= (unsigned(Negative ? -value : value) & 255u) << (8 * i);
        }
        out.a[p] = bytes;
        const float low = bias[p * 64 + lane] - 18.f;
        const float high = bias[p * 64 + lane + 32] - 18.f;
        const __half2 shifted = __floats2half2_rn(low, high);
        // The simple bounded lattice makes every partial sum exact in FP16.
        if (!(low >= -19.5f && low <= -16.f && high >= -19.5f && high <= -16.f &&
              __half2float(__low2half(shifted)) == low && __half2float(__high2half(shifted)) == high &&
              bias[p * 64 + lane] == __float2int_rn(bias[p * 64 + lane] * 64.f) / 64.f &&
              bias[p * 64 + lane + 32] == __float2int_rn(bias[p * 64 + lane + 32] * 64.f) / 64.f))
            asm volatile("trap;");
        out.a[p + 2] = pack_half2(shifted);
    }
    return out;
}

template<bool SignedMasks>
__device__ __forceinline__ SpikeTile recurrence(const RowWeights& w, SpikeTile source) {
    unsigned b = __byte_perm(source.b[0], source.b[1], 0x7531);
    if constexpr (!SignedMasks) b = (b >> 2) & 0x01010101u;
    int acc[4];
    // Integer dot in [-128,128]. Adding it to the half encoding of 18
    // yields the half encoding of 18 + dot/64, entirely in the [16,32) binade.
    constexpr int anchor = 0x4c80;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=r"(acc[0]), "=r"(acc[1]), "=r"(acc[2]), "=r"(acc[3])
        : "r"(w.a[0]), "r"(w.a[1]), "r"(b), "r"(anchor));
    SpikeTile out;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const unsigned raw = __byte_perm(acc[2*p], acc[2*p+1], 0x5410);
        out.b[p] = pack_half2(__hadd2(unpack_half2(raw), unpack_half2(w.a[p+2])));
    }
    return out;
}
} // namespace region_lattice
