#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

// Match inside_cross_sched_p4r023 in .vast-next/inside_combo.sh. The ordinary
// header defaults describe the older 40-CTA, 14-CUDA-group shape.
#ifndef HYBRID_REGION_RESIDENT_CTAS
#define HYBRID_REGION_RESIDENT_CTAS 46
#define SHD_FULL_UNDEF_RESIDENT_CTAS
#endif
#ifndef HYBRID_REGION_COMPUTE_WARPS
#define HYBRID_REGION_COMPUTE_WARPS 12
#define SHD_FULL_UNDEF_COMPUTE_WARPS
#endif
#ifndef HYBRID_REGION_CAPACITY_GROUPS
#define HYBRID_REGION_CAPACITY_GROUPS 12
#define SHD_FULL_UNDEF_CAPACITY_GROUPS
#endif
#include "../../.vast-next/inside_fold_schedule/region_matched.hpp"
#ifdef SHD_FULL_UNDEF_RESIDENT_CTAS
#undef HYBRID_REGION_RESIDENT_CTAS
#undef SHD_FULL_UNDEF_RESIDENT_CTAS
#endif
#ifdef SHD_FULL_UNDEF_COMPUTE_WARPS
#undef HYBRID_REGION_COMPUTE_WARPS
#undef SHD_FULL_UNDEF_COMPUTE_WARPS
#endif
#ifdef SHD_FULL_UNDEF_CAPACITY_GROUPS
#undef HYBRID_REGION_CAPACITY_GROUPS
#undef SHD_FULL_UNDEF_CAPACITY_GROUPS
#endif

namespace shd::full {

inline constexpr char production_variant[] = "inside_cross_sched_p4r023";
// Matches the archived source build; the snapshot hashes the topology, not
// the seed-specific values of the parameter slab.
inline constexpr char production_binary_sha256[] =
    "323bad46a9480b72c228ae7b22d542fb1da536031e56cdcb0444e89d9fd0d4ea";
inline constexpr char topology_snapshot_sha256[] =
    "d1c8e9842cf3dfc0744367b88d7e9804b0bcf619d3755dd5e8b64f09dec05043";

inline constexpr int blocks = region_graph::compute_block_count;
inline constexpr int warps_per_block = region_graph::compute_warps_per_block;
inline constexpr int warps = region_graph::compute_warp_count;
inline constexpr int regions_count = region_graph::roi_count;
inline constexpr int tiles_per_warp = region_graph::tensor_tiles_per_warp;
inline constexpr int cuda_groups = region_graph::cuda_groups_per_warp;
inline constexpr int pairs_per_warp = cuda_groups / 2;
inline constexpr int tensor_fanin = region_graph::matched_tensor_fanin;
inline constexpr int portal_lanes = region_graph::matched_portal_lanes;
inline constexpr float region_gain = 1.f / 2048.f;
// FAST_LIF_LEAK 0.9131f in hybrid_ring_config.cuh, rounded to binary16.
inline constexpr float leak = 0.9130859375f;
inline constexpr float threshold = 1.f;

static_assert(blocks == 46 && regions_count == 998);
#ifdef SHD_WIDTH_BENCH
static_assert(warps_per_block >= 10 && warps_per_block <= 12);
#else
static_assert(warps_per_block == 12);
#endif
static_assert(tiles_per_warp == 12 && cuda_groups == 12 && tensor_fanin == 16);
static_assert(region_graph::matched_cuda_inputs == 2 && !region_graph::matched_local_portal_clique);

inline constexpr int lanes = region_graph::cuda_group_cells;
inline constexpr int tile_cells = region_graph::tensor_tile_cells;
inline constexpr int pair_cells = 2 * lanes;
inline constexpr int tensor_cells = tile_cells * tiles_per_warp;
inline constexpr int cuda_cells = lanes * cuda_groups;
inline constexpr int cells_per_warp = tensor_cells + cuda_cells;
inline constexpr int neurons = cells_per_warp * warps;
inline constexpr int tensor_bias_offset = 256 * tiles_per_warp;
inline constexpr int cuda_weight_offset = tensor_bias_offset + tensor_cells;
inline constexpr int cuda_bias_offset = cuda_weight_offset + 2 * cuda_cells;
inline constexpr int cuda_return_offset = cuda_bias_offset + cuda_cells;
inline constexpr int slab_stride = cuda_return_offset + cuda_cells;
inline constexpr int parameters = slab_stride * warps;
inline constexpr int synaptic_weights = parameters - neurons;

struct TensorTile {
    int first_cell;
    int source_cell;
    int first_weight;
    int first_bias;
    int return_cell[2];    // CUDA return source aligned to this fragment, or -1.
    int return_weight[2];
};

struct CudaPair {
    int first_cell;
    int input_cell[2];
    int first_weight;     // Layout [half2 element][input][lane].
    int first_bias;
    int first_return;
};

struct Region {
    int warp;             // Logical warp ID and native weight slab index.
    int community;
    int first_tile;       // Index in tensors.
    int tiles;
    int first_pair;       // Index in cuda_pairs.
    int pairs;
    int portal_cell;      // First 30 low-half lanes are the publication mask.
    int cells;
};

struct Graph {
    std::array<TensorTile, warps * tiles_per_warp> tensors{};
    std::array<CudaPair, warps * pairs_per_warp> cuda_pairs{};
    std::array<Region, regions_count> regions{};
    std::array<int, regions_count + 1> roi_offsets{};
    std::array<int, warps + 1> warp_roi_offsets{};
    std::array<int, blocks + 1> block_roi_offsets{};
    std::vector<std::uint16_t> roi_sources;
    std::vector<std::uint16_t> neuron_roi;
};

inline Graph make_graph() {
    const auto production = region_graph::build_matched();
    Graph graph;
    std::copy_n(production.warp_roi_start.begin(), warps + 1, graph.warp_roi_offsets.begin());
    std::copy_n(production.block_roi_start.begin(), blocks + 1, graph.block_roi_offsets.begin());
    graph.neuron_roi.assign(neurons, std::numeric_limits<std::uint16_t>::max());
    for (int roi = 0; roi < regions_count; ++roi) {
        const int warp = production.warp[roi];
        const int cell_base = warp * cells_per_warp;
        const int weight_base = warp * slab_stride;
        const int first_tile = production.tensor_first[roi];
        const int tile_count = production.tensor_tiles[roi];
        const int first_pair = production.cuda_first[roi] / 2;
        const int pair_count = production.cuda_groups[roi] / 2;
        graph.regions[roi] = {warp, production.community[roi], warp * tiles_per_warp + first_tile,
            tile_count, warp * pairs_per_warp + first_pair, pair_count,
            cell_base + tensor_cells + first_pair * pair_cells, production.size[roi]};

        graph.roi_offsets[roi] = static_cast<int>(graph.roi_sources.size());
        for (const int neighbor : production.neighbors[roi]) {
            graph.roi_sources.push_back(static_cast<std::uint16_t>(neighbor));
        }

        for (int offset = 0; offset < tile_count; ++offset) {
            const int tile = first_tile + offset;
            const int next = first_tile + (offset + 1) % tile_count;
            const int cell = cell_base + tile_cells * tile;
            graph.tensors[warp * tiles_per_warp + tile] = {
                cell, cell_base + tile_cells * next, weight_base + 256 * tile,
                weight_base + tensor_bias_offset + tile_cells * tile, {-1, -1}, {-1, -1}};
            std::fill_n(graph.neuron_roi.begin() + cell, tile_cells, static_cast<std::uint16_t>(roi));
        }

        for (int offset = 0; offset < pair_count; ++offset) {
            const int pair = first_pair + offset;
            // Mirrors pair_region and tensor_slot in region_snn_device.cuh.
            const int tile = first_tile + offset / 2;
            const int fragment = offset % 2;
            const int next = first_tile + (offset / 2 + 1) % tile_count;
            const int cell = cell_base + tensor_cells + pair_cells * pair;
            const int return_index = weight_base + cuda_return_offset + pair_cells * pair;
            graph.cuda_pairs[warp * pairs_per_warp + pair] = {
                cell, {cell_base + tile_cells * tile + pair_cells * fragment,
                       cell_base + tile_cells * next + pair_cells * fragment},
                weight_base + cuda_weight_offset + 2 * pair_cells * pair,
                weight_base + cuda_bias_offset + pair_cells * pair, return_index};
            auto& target_tile = graph.tensors[warp * tiles_per_warp + tile];
            target_tile.return_cell[fragment] = cell;
            target_tile.return_weight[fragment] = return_index;
            std::fill_n(graph.neuron_roi.begin() + cell, pair_cells, static_cast<std::uint16_t>(roi));
        }
    }
    graph.roi_offsets[regions_count] = static_cast<int>(graph.roi_sources.size());
    return graph;
}

constexpr int tensor_cell_offset(int row, int column) {
    // The D fragment and the kernel's exported state share this order.
    return (2 * (row / 8) + column % 2) * lanes + 4 * (row % 8) + column / 2;
}

// Expand only local synapses on demand. A production-slab slot may appear
// eight times here when a Tensor A coefficient is shared across D columns.
// Regional input is represented separately by the CSR and the 30 portal lanes.
template<class Visit>
void for_each_local_edge(const Graph& graph, Visit&& visit) {
    for (const auto& tile : graph.tensors) {
        for (int row = 0; row < 16; ++row) {
            for (int input = 0; input < tensor_fanin; ++input) {
                const int parameter = tile.first_weight + 16 * row + input;
                for (int column = 0; column < 8; ++column) {
                    const int source = tile.source_cell + tensor_cell_offset(column + 8 * (input / 8), input % 8);
                    const int target = tile.first_cell + tensor_cell_offset(row, column);
                    visit(source, target, parameter);
                }
            }
        }
    }
    for (const auto& pair : graph.cuda_pairs) {
        for (int offset = 0; offset < pair_cells; ++offset) {
            const int input_weight = pair.first_weight + offset + lanes * (offset / lanes);
            const int scalar = pair.first_cell + offset;
            visit(pair.input_cell[0] + offset, scalar, input_weight);
            visit(pair.input_cell[1] + offset, scalar, input_weight + lanes);
            visit(scalar, pair.input_cell[0] + offset, pair.first_return + offset);
        }
    }
}

struct Statistics {
    std::int64_t tensor_edges;
    std::int64_t cuda_edges;
    std::int64_t regional_edges;
    int min_roi_degree;
    int max_roi_degree;
};

inline Statistics statistics(const Graph& graph) {
    Statistics stats{std::int64_t(tensor_cells) * warps * tensor_fanin,
        std::int64_t(cuda_cells) * warps * 3, 0, regions_count, 0};
    for (int roi = 0; roi < regions_count; ++roi) {
        const auto degree = graph.roi_offsets[roi + 1] - graph.roi_offsets[roi];
        stats.regional_edges += std::int64_t(portal_lanes) * degree * graph.regions[roi].cells;
        stats.min_roi_degree = std::min(stats.min_roi_degree, degree);
        stats.max_roi_degree = std::max(stats.max_roi_degree, degree);
    }
    return stats;
}

// Canonical little-endian snapshot for hashing and provenance. Never writes
// C++ padding. The final sections are CSR source IDs and per-neuron ROI IDs.
inline void write_snapshot(const Graph& graph, std::ostream& out) {
    out.write("SHDFULL1", 8);
    const auto word = [&out](std::uint32_t value) {
        const char bytes[]{static_cast<char>(value & 255), static_cast<char>((value >> 8) & 255),
            static_cast<char>((value >> 16) & 255), static_cast<char>((value >> 24) & 255)};
        out.write(bytes, sizeof(bytes));
    };
    const auto short_word = [&out](std::uint16_t value) {
        const char bytes[]{static_cast<char>(value & 255), static_cast<char>((value >> 8) & 255)};
        out.write(bytes, sizeof(bytes));
    };
    for (const int value : {blocks, warps_per_block, tiles_per_warp, cuda_groups, regions_count, neurons,
                            slab_stride, portal_lanes, 2048}) word(value);
    for (const auto& tile : graph.tensors) {
        for (const int value : {tile.first_cell, tile.source_cell, tile.first_weight, tile.first_bias,
                                tile.return_cell[0], tile.return_cell[1],
                                tile.return_weight[0], tile.return_weight[1]}) word(value);
    }
    for (const auto& pair : graph.cuda_pairs) {
        for (const int value : {pair.first_cell, pair.input_cell[0], pair.input_cell[1],
                                pair.first_weight, pair.first_bias, pair.first_return}) word(value);
    }
    for (const auto& region : graph.regions) {
        for (const int value : {region.warp, region.community, region.first_tile, region.tiles,
                                region.first_pair, region.pairs, region.portal_cell, region.cells}) word(value);
    }
    for (const int offset : graph.warp_roi_offsets) word(offset);
    for (const int offset : graph.block_roi_offsets) word(offset);
    for (const int offset : graph.roi_offsets) word(offset);
    for (const auto source : graph.roi_sources) short_word(source);
    for (const auto roi : graph.neuron_roi) short_word(roi);
    if (!out) throw std::runtime_error("could not write complete SHD production graph snapshot");
}

}  // namespace shd::full
