#pragma once

#include "shd_full_graph.hpp"

// One affine projection per board. Each pulse permutes its 998 outputs
// across receivers, preserving the multiset of input currents at that tick.
namespace cube_shift {
constexpr int n = shd::full::regions_count;
constexpr int stride = (n + 1) / 3;

#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT && (defined(SHD_CUBE_TRAIN) || defined(SHD_CUBE_COUNTS))
constexpr bool enabled = true;
#else
constexpr bool enabled = false;
#endif

__host__ __device__ __forceinline__ int offset(int tick) {
#if defined(SHD_CUBE_SWAP_LATE) && SHD_CUBE_SWAP_LATE
    // Diagnostic counterfactual. Keep pulse zero, swap the two later
    // projections without changing their sum or the number of updates.
    return tick == 20 ? stride : tick == 10 ? 2 * stride : 0;
#else
    return tick == 10 ? stride : tick == 20 ? 2 * stride : 0;
#endif
}

// Forward gather: current[t, receiver] = z[source(receiver,t)].
__host__ __device__ __forceinline__ int source(int receiver, int tick) {
    if constexpr (!enabled) return receiver;
    const int i = receiver + offset(tick);
    return i < n ? i : i - n;
}

// Inverse permutation for both inference scatter and the adjoint gather.
__host__ __device__ __forceinline__ int destination(int projected, int tick) {
    if constexpr (!enabled) return projected;
    const int i = projected - offset(tick);
    return i < 0 ? i + n : i;
}
} // namespace cube_shift
