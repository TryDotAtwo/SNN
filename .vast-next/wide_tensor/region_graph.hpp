#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#ifndef HYBRID_REGION_COMPUTE_WARPS
#define HYBRID_REGION_COMPUTE_WARPS 12
#endif
#ifndef HYBRID_REGION_RESIDENT_CTAS
#define HYBRID_REGION_RESIDENT_CTAS 40
#endif

namespace region_graph {

inline constexpr int roi_count = 998;
inline constexpr int community_count = 66;
inline constexpr int block_count = 40;
inline constexpr int warps_per_block = 12;
inline constexpr int warp_count = block_count * warps_per_block;
inline constexpr int triple_blocks = 38;
inline constexpr int compute_block_count = HYBRID_REGION_RESIDENT_CTAS;
inline constexpr int compute_warps_per_block = HYBRID_REGION_COMPUTE_WARPS;
inline constexpr int compute_warp_count = compute_block_count * compute_warps_per_block;
inline constexpr bool desktop_layout = compute_block_count == 46;
inline constexpr int max_regions_per_block = 2 * warps_per_block + 1;
#ifndef HYBRID_REGION_CAPACITY_GROUPS
#define HYBRID_REGION_CAPACITY_GROUPS 14
#endif
inline constexpr int canonical_cuda_groups = 14;
inline constexpr int cuda_groups_per_warp = HYBRID_REGION_CAPACITY_GROUPS;
static_assert(cuda_groups_per_warp >= 6 && cuda_groups_per_warp % 2 == 0 &&
              cuda_groups_per_warp <= 24, "even CUDA groups must fit in available Tensor slots");
#ifndef HYBRID_REGION_CAPACITY_TILES
#define HYBRID_REGION_CAPACITY_TILES 12
#endif
inline constexpr int canonical_tensor_tiles = 12;
inline constexpr int tensor_tiles_per_warp = HYBRID_REGION_CAPACITY_TILES;
inline constexpr int cuda_group_cells = 32;
inline constexpr int tensor_tile_cells = 128;
inline constexpr std::uint32_t seed = 42;
inline constexpr int random_edge_attempts = 1727;
inline constexpr int community_swaps = 190;
static_assert(roi_count == 2 * warp_count + triple_blocks);
static_assert(compute_block_count == block_count || desktop_layout);
static_assert(desktop_layout ? (compute_warps_per_block == 10 || compute_warps_per_block == 11)
                            : (compute_warps_per_block == 11 || compute_warps_per_block == warps_per_block));

struct Graph {
    std::array<std::vector<int>, roi_count> neighbors;
    std::array<int, roi_count> community, warp, block, size;
    std::array<int, roi_count> cuda_first, cuda_groups, tensor_first, tensor_tiles;
    // The final entries are sentinels. Both groupings use contiguous ROI IDs.
    std::array<int, std::max(warp_count, compute_warp_count) + 1> warp_roi_start;
    std::array<int, std::max(block_count, compute_block_count) + 1> block_roi_start;
};

inline int sample_roi(std::uint32_t& random_state) {
    random_state = random_state * std::uint32_t{1664525} + std::uint32_t{1013904223};
    return static_cast<int>((std::uint64_t{random_state} * roi_count) >> 32);
}

inline Graph build() {
    Graph graph{};
    const auto add_edge = [&](int a, int b) {
        if (a == b) return;
        graph.neighbors[a].push_back(b);
        graph.neighbors[b].push_back(a);
    };
    for (int roi = 0; roi < roi_count; ++roi) {
        for (int step = 1; step <= 7; ++step) add_edge(roi, (roi + step) % roi_count);
        if (roi % 10 < 2) add_edge(roi, (roi + 8) % roi_count);
        graph.community[roi] = roi * community_count / roi_count;
    }

    std::uint32_t random_state = seed;
    for (int attempt = 0; attempt < random_edge_attempts; ++attempt) {
        const int a = sample_roi(random_state);
        const int b = sample_roi(random_state);
        add_edge(a, b);
    }
    for (int i = 0; i < community_swaps; ++i) {
        const int a = sample_roi(random_state);
        const int b = sample_roi(random_state);
        std::swap(graph.community[a], graph.community[b]);
    }
    for (auto& neighbors : graph.neighbors) {
        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }

    int roi = 0;
    for (int block = 0; block < block_count; ++block) {
        graph.block_roi_start[block] = roi;
        for (int slot = 0; slot < warps_per_block; ++slot) {
            const int warp = block * warps_per_block + slot;
            graph.warp_roi_start[warp] = roi;
            const bool triple = slot == 0 && block < triple_blocks;
            const int regions = triple ? 3 : 2;
            const int tiles = canonical_tensor_tiles / regions;
            // Keep each half2 pair in one ROI.
            const int paired_groups = canonical_cuda_groups / 2 / regions;
            int cuda_first = 0;
            for (int region = 0; region < regions; ++region, ++roi) {
                const int groups = region + 1 == regions
                    ? canonical_cuda_groups - cuda_first : 2 * paired_groups;
                graph.warp[roi] = warp;
                graph.block[roi] = block;
                graph.cuda_first[roi] = cuda_first;
                graph.cuda_groups[roi] = groups;
                graph.tensor_first[roi] = region * tiles;
                graph.tensor_tiles[roi] = tiles;
                graph.size[roi] = groups * cuda_group_cells + tiles * tensor_tile_cells;
                cuda_first += groups;
            }
        }
    }
    graph.warp_roi_start[warp_count] = roi;
    graph.block_roi_start[block_count] = roi;
    return graph;
}

} // namespace region_graph


