#pragma once

#include "region_graph.hpp"

#ifndef HYBRID_REGION_LAUNCH_BLOCKS
#define HYBRID_REGION_LAUNCH_BLOCKS 46
#endif

#ifdef __CUDACC__
#define REGION_LAUNCH_HD __host__ __device__
#else
#define REGION_LAUNCH_HD
#endif

namespace region_launch {

// Distribute consecutive logical warps across physical CTAs without rebuilding
// the graph. Consecutive quotient ranges distribute the shorter blocks evenly.
constexpr int blocks = HYBRID_REGION_LAUNCH_BLOCKS;
constexpr int warps = region_graph::compute_warp_count;
constexpr int compute_warps = (warps + blocks - 1) / blocks;
constexpr int max_regions_per_block = 3 * compute_warps;
static_assert(region_graph::compute_warps_per_block == 11);
static_assert(blocks > 0 && blocks <= warps);
static_assert(compute_warps > 0 && compute_warps < 32);
static_assert(max_regions_per_block <= 32);

REGION_LAUNCH_HD constexpr int first_warp(int block) {
    return (block * warps + blocks / 2) / blocks;
}

REGION_LAUNCH_HD constexpr int active_warps(int block) {
    return first_warp(block + 1) - first_warp(block);
}

constexpr int block_of_warp(int warp) {
    return ((warp + 1) * blocks - 1 - blocks / 2) / warps;
}

inline int block_of(const region_graph::Graph& graph, int roi) {
    return block_of_warp(graph.warp[roi]);
}

inline int first_roi(const region_graph::Graph& graph, int block) {
    return graph.warp_roi_start[first_warp(block)];
}

} // namespace region_launch

#undef REGION_LAUNCH_HD
