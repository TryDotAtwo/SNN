#pragma once

#include <cstdlib>
#include <tuple>
#include "region_graph.hpp"

#ifndef HYBRID_REGION_ALIGNED_MIN_SUBBLOCK_WARPS
#define HYBRID_REGION_ALIGNED_MIN_SUBBLOCK_WARPS 1
#endif

namespace region_launch {

constexpr int split_blocks = 6;
constexpr int blocks = region_graph::block_count + split_blocks;
constexpr int warps = region_graph::compute_warp_count;
constexpr int compute_warps = region_graph::compute_warps_per_block;
constexpr int max_regions_per_block = region_graph::max_regions_per_block;
constexpr int min_split_warps = HYBRID_REGION_ALIGNED_MIN_SUBBLOCK_WARPS;
constexpr int relay_plan_source_offset = 3;
static_assert(compute_warps == 11);
static_assert(min_split_warps >= 1 && 2 * min_split_warps <= compute_warps);

struct Placement {
    std::array<int, blocks + 1> warp_start{};
    std::array<int, warps> block_for_warp{};

    int first_roi(const region_graph::Graph& graph, int block) const {
        return graph.warp_roi_start[warp_start[block]];
    }

    int block_of(const region_graph::Graph& graph, int roi) const {
        return block_for_warp[graph.warp[roi]];
    }
};

inline Placement build(const region_graph::Graph& graph) {
    using Candidate = std::tuple<int, int, int, int>;
    std::array<Candidate, region_graph::block_count> candidate{};
    for (int block = 0; block < region_graph::block_count; ++block) {
        const int first = graph.block_roi_start[block];
        const int end = graph.block_roi_start[block + 1];
        Candidate best{region_graph::roi_count * region_graph::roi_count, 0, block, 0};
        for (int slot = min_split_warps; slot <= compute_warps - min_split_warps; ++slot) {
            const int middle = graph.warp_roi_start[block * compute_warps + slot];
            int cut = 0;
            for (int roi = first; roi < middle; ++roi)
                for (int neighbor : graph.neighbors[roi])
                    cut += neighbor >= middle && neighbor < end;
            best = std::min(best, Candidate{cut, std::abs(compute_warps - 2 * slot), block, slot});
        }
        candidate[block] = best;
    }
    std::sort(candidate.begin(), candidate.end());
    std::array<int, region_graph::block_count> split{};
    for (int i = 0; i < split_blocks; ++i)
        split[std::get<2>(candidate[i])] = std::get<3>(candidate[i]);

    Placement placement;
    int next = 0;
    for (int block = 0; block < region_graph::block_count; ++block) {
        const int start = block * compute_warps;
        placement.warp_start[next++] = start;
        if (split[block]) placement.warp_start[next++] = start + split[block];
    }
    placement.warp_start[next] = warps;
    for (int block = 0; block < blocks; ++block)
        for (int warp = placement.warp_start[block]; warp < placement.warp_start[block + 1]; ++warp)
            placement.block_for_warp[warp] = block;
    return placement;
}

} // namespace region_launch
