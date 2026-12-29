#pragma once

// Default graph and weight placement reproduce the 952,320-cell independent wave.
#ifndef RING_TENSOR_TILES
#define RING_TENSOR_TILES 12
#endif
#ifndef RING_CUDA_GROUPS
#define RING_CUDA_GROUPS 14
#endif
#ifndef RING_LOCAL_EDGES
#define RING_LOCAL_EDGES 2
#endif
#ifndef HYBRID_SHARED_CUDA_EDGES
#define HYBRID_SHARED_CUDA_EDGES 2
#endif
#ifndef HYBRID_RING_PAIRED_PORTS
#define HYBRID_RING_PAIRED_PORTS 1
#endif
#ifndef FAST_LIF_LEAK
#define FAST_LIF_LEAK 0.9131f
#endif

#include "fast_warp.cuh"
#include "hybrid_add_check.hpp"
#include "warp_wave_bench.cuh"

namespace hybrid_ring {
constexpr int tiles = RING_TENSOR_TILES;
constexpr int groups = RING_CUDA_GROUPS;
constexpr int inputs = RING_LOCAL_EDGES;
constexpr int cells = 128 * tiles + 32 * groups;
constexpr unsigned max_ticks = 65535;
static_assert(groups >= 2 && groups <= 4 * tiles && inputs > 0);
const void* production_kernel(int mode);
size_t mode_bytes(int mode, int w);
bool legal_width(int mode, int w);

inline bool global_mode(int mode) { return mode >= 10 && mode <= 12; }
inline int compute_warps(int mode, int physical_warps) { return physical_warps - (mode == 12); }

// Global modes use the same launch type. The fallback bounds the grid
// by occupancy but makes no cross-block concurrent scheduling guarantee.
inline int global_launch_type() {
    return warp_bench::runner().device.cooperativeLaunch ? 1 : 2;
}

inline size_t bytes(int w, bool exchange) {
    return exchange ? fast_warp::ring_shared_bytes(tiles, groups, inputs, w * 32)
                    : fast_warp::hybrid_shared_bytes(tiles, groups, inputs, w * 32);
}
} // namespace hybrid_ring
