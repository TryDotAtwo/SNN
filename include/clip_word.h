// SPDX-License-Identifier: Apache-2.0
// An output reads one source. A packet maps old state to new state simultaneously.
// Four independent bytes per descriptor, no assumption on host byte order.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define GLM_INLINE __host__ __device__ __forceinline__
#else
#define GLM_INLINE inline
#endif

namespace gpu_lm {
using Word = uint32_t;
GLM_INLINE int lo(int a, int b) { return a < b ? a : b; }
GLM_INLINE int hi(int a, int b) { return a > b ? a : b; }
GLM_INLINE int clip(int x, int l, int r) { return lo(hi(x, l), r); }
GLM_INLINE int first(Word w) { return int(w & 255u); }
GLM_INLINE int last(Word w) { return int((w >> 8) & 255u); }
GLM_INLINE int start(Word w) { return int((w >> 16) & 255u); }
GLM_INLINE int src(Word w) { return int(w >> 24); }

// Preconditions: 0 <= a,b,p <= 255, 0 <= cut <= 255 - abs(b-a)
// when a != b. The constant map ignores p and cut.
GLM_INLINE Word make(int a, int b, int cut, int p) {
    Word w = Word(a) | (Word(b) << 8);
    return a == b ? w : w | (Word(cut) << 16) | (Word(p) << 24);
}
GLM_INLINE Word identity(int p) { return make(0, 255, 0, p); }
// y = clamp(s*x + d, l, r), s in {-1,0,1}, 0<=l<=r<=255.
// Reduction to [-255,510] is exact for every signed int d.
GLM_INLINE Word leaf(int p, int s, int d, int l=0, int r=255) {
    d = clip(d, -255, 510);
    int a = clip(d, l, r);
    int b = clip(s * 255 + d, l, r);
    return make(a, b, s * (a - d), p);
}
GLM_INLINE int apply(Word w, int x) {
    int a = first(w), b = last(w), t = hi(x - start(w), 0);
    return b >= a ? lo(a + t, b) : hi(a - t, b);
}
// Compute outer(inner(x)). Caller has already selected inner = prev[src(outer)].
// In particular an outer reflection reverses the endpoints, never time order.
GLM_INLINE Word compose(Word inner, Word outer) {
    int a = first(inner), b = last(inner), k = start(outer);
    int span = hi(first(outer), last(outer)) - lo(first(outer), last(outer));
    int extra = a <= b ? hi(k - a, 0) : hi(a - (k + span), 0);
    return make(apply(outer, a), apply(outer, b), start(inner) + extra, src(inner));
}
} // namespace gpu_lm
#undef GLM_INLINE
