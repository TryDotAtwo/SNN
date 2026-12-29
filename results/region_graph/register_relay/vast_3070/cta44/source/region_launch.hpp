#pragma once

#include "region_graph.hpp"

#ifndef HYBRID_REGION_LAUNCH_COMPUTE_WARPS
#define HYBRID_REGION_LAUNCH_COMPUTE_WARPS HYBRID_REGION_COMPUTE_WARPS
#endif

namespace region_launch {

// Pack consecutive logical warps into physical CTAs without rebuilding the graph.
constexpr int compute_warps = HYBRID_REGION_LAUNCH_COMPUTE_WARPS;
static_assert(compute_warps > 0 && compute_warps < 32);
static_assert(region_graph::compute_warp_count % compute_warps == 0);
constexpr int blocks = region_graph::compute_warp_count / compute_warps;
constexpr int max_regions_per_block = region_graph::max_regions_per_block;

inline int block_of(const region_graph::Graph& graph, int roi) {
    return graph.warp[roi] / compute_warps;
}

inline int first_roi(const region_graph::Graph& graph, int block) {
    return graph.warp_roi_start[block * compute_warps];
}

} // namespace region_launch
