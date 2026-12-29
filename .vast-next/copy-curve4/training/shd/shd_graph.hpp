#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace shd {

struct Edge {
    int source;
    int target;
    int parameter;
};

struct Graph {
    int hidden = 640;
    int parameters = 0;
    std::vector<Edge> edges;
};

inline constexpr int region_count = 2;
inline constexpr int tensor_rows = 16;
inline constexpr int tensor_columns = 8;
inline constexpr int lanes = 32;
inline constexpr int portal_lanes = 30;
inline constexpr float reference_portal_gain = 1.f / 2048.f;

namespace graph_detail {

struct Layout {
    int tiles_per_region;
    int pairs_per_region;

    constexpr int tensor_cells_per_region() const {
        return tiles_per_region * tensor_rows * tensor_columns;
    }

    constexpr int tensor_cells() const {
        return region_count * tensor_cells_per_region();
    }

    constexpr int cuda_cells_per_region() const { return pairs_per_region * 2 * lanes; }
    constexpr int cuda_cells() const { return region_count * cuda_cells_per_region(); }
    constexpr int hidden() const { return tensor_cells() + cuda_cells(); }

    constexpr int neuron_region(int neuron) const {
        if (neuron < tensor_cells()) return neuron / tensor_cells_per_region();
        return (neuron - tensor_cells()) / cuda_cells_per_region();
    }

    constexpr int cuda_neuron(int region, int offset) const {
        return tensor_cells() + region * cuda_cells_per_region() + offset;
    }
};

inline constexpr Layout pilot{2, 1};
inline constexpr Layout compute_warp{6, 3};

constexpr int tile_cell(int tile, int fragment, int lane, int half) {
    return tile * tensor_rows * tensor_columns + (2 * fragment + half) * lanes + lane;
}

// Match the persistent kernel's (fragment, half2 element, lane) export order.
constexpr int tensor_neuron(int tile, int row, int column) {
    const int lane = (row % 8) * 4 + column / 2;
    return tile_cell(tile, row / 8, lane, column % 2);
}

inline Graph hybrid_graph(Layout layout) {
    Graph graph{layout.hidden(), 0, {}};
    const int tensor_edges = layout.tensor_cells() * tensor_rows;
    const int cuda_edges = layout.cuda_cells() * 3;
    const int portal_edges = graph.hidden * portal_lanes;
    graph.edges.reserve(tensor_edges + cuda_edges + portal_edges);

    // The .m16n8k16 output C[r,c] reads A[r,k] B[k,c]. Reusing the C
    // register layout for B makes B[k,c] the source tile's neuron
    // C[c + 8 * (k / 8), k % 8]. Each A weight serves all eight c values.
    for (int tile = 0; tile < region_count * layout.tiles_per_region; ++tile) {
        const int region_first = (tile / layout.tiles_per_region) * layout.tiles_per_region;
        const int source_tile = region_first + (tile + 1 - region_first) % layout.tiles_per_region;
        for (int row = 0; row < tensor_rows; ++row) {
            for (int input = 0; input < tensor_rows; ++input) {
                const int parameter = graph.parameters++;
                for (int column = 0; column < tensor_columns; ++column) {
                    const int source = tensor_neuron(source_tile, column + 8 * (input / 8), input % 8);
                    const int target = tensor_neuron(tile, row, column);
                    graph.edges.push_back({source, target, parameter});
                }
            }
        }
    }

    // Each CUDA half2 pair occupies one consecutive Tensor fragment slot
    // in its region. It reads the corresponding fragment from its tile and
    // the next tile, then returns to its own slot (region_snn::tensor_slot).
    for (int region = 0; region < region_count; ++region) {
        const int first_tile = region * layout.tiles_per_region;
        for (int pair = 0; pair < layout.pairs_per_region; ++pair) {
            const int tile_offset = pair / 2;
            const int fragment = pair % 2;
            const int next_offset = (tile_offset + 1) % layout.tiles_per_region;
            const int first_cuda = layout.cuda_neuron(region, pair * 2 * lanes);
            for (int half = 0; half < 2; ++half) {
                for (int lane = 0; lane < lanes; ++lane) {
                    const int scalar = first_cuda + half * lanes + lane;
                    const int a = tile_cell(first_tile + tile_offset, fragment, lane, half);
                    const int b = tile_cell(first_tile + next_offset, fragment, lane, half);
                    graph.edges.push_back({a, scalar, graph.parameters++});
                    graph.edges.push_back({b, scalar, graph.parameters++});
                    graph.edges.push_back({scalar, a, graph.parameters++});
                }
            }
        }
    }

    // A count times one shared gain broadcasts to the entire receiving
    // region. The trainer can learn one gain per direction.
    for (int region = 0; region < region_count; ++region) {
        const int parameter = graph.parameters++;
        for (int target = 0; target < graph.hidden; ++target) {
            if (layout.neuron_region(target) == region) continue;
            for (int lane = 0; lane < portal_lanes; ++lane) {
                graph.edges.push_back({layout.cuda_neuron(region, lane), target, parameter});
            }
        }
    }
    return graph;
}

inline void rewire(Graph& graph, std::uint32_t seed) {
    // Directed double-edge swaps preserve every node's in/out degrees and
    // every parameter's number of copies. The graph stays simple.
    std::vector<unsigned char> exists(std::size_t(graph.hidden) * graph.hidden, 0);
    const auto index = [&graph](int source, int target) {
        return std::size_t(source) * graph.hidden + target;
    };
    for (const auto& edge : graph.edges) exists[index(edge.source, edge.target)] = 1;

    std::mt19937 generator(seed);
    const std::size_t edge_count = graph.edges.size();
    std::uniform_int_distribution<std::size_t> sample(0, edge_count - 1);
    const std::size_t swap_target = 8 * edge_count;
    for (std::size_t swaps = 0, attempts = 0; swaps < swap_target; ++attempts) {
        if (attempts == 128 * edge_count) throw std::runtime_error("SHD graph rewiring did not converge");
        auto& a = graph.edges[sample(generator)];
        auto& b = graph.edges[sample(generator)];
        if (a.source == b.source || a.target == b.target || a.source == b.target || b.source == a.target)
            continue;
        const auto ab = index(a.source, b.target);
        const auto ba = index(b.source, a.target);
        if (exists[ab] || exists[ba]) continue;

        exists[index(a.source, a.target)] = 0;
        exists[index(b.source, b.target)] = 0;
        exists[ab] = 1;
        exists[ba] = 1;
        std::swap(a.target, b.target);
        ++swaps;
    }

    // Leave the tie-size distribution intact while shuffling where weight
    // copies occur, including the two heavily shared portal scalars.
    for (std::size_t i = edge_count - 1; i > 0; --i) {
        std::uniform_int_distribution<std::size_t> prefix(0, i);
        std::swap(graph.edges[i].parameter, graph.edges[prefix(generator)].parameter);
    }
}

}  // namespace graph_detail

inline constexpr int tiles_per_region = graph_detail::pilot.tiles_per_region;
inline constexpr int tensor_cells = graph_detail::pilot.tensor_cells();
inline constexpr int cuda_cells_per_region = graph_detail::pilot.cuda_cells_per_region();
inline constexpr int hybrid_hidden = graph_detail::pilot.hidden();
inline constexpr int wide_hybrid_hidden = graph_detail::compute_warp.hidden();

inline constexpr int neuron_region(int neuron) { return graph_detail::pilot.neuron_region(neuron); }

inline constexpr int portal_neuron(int region, int lane) {
    return graph_detail::pilot.cuda_neuron(region, lane);
}

inline Graph make_graph(const std::string& model, int hidden, std::uint32_t seed) {
    if (hidden <= 0) throw std::invalid_argument("SHD hidden layer size must be positive");
    if (model == "feedforward") return Graph{hidden, 0, {}};
    if (model != "hybrid" && model != "random") throw std::invalid_argument("unknown SHD model: " + model);
    if (hidden != hybrid_hidden && hidden != wide_hybrid_hidden) {
        throw std::invalid_argument("SHD hybrid and random graphs require 640 or 1920 neurons");
    }
    const auto layout = hidden == hybrid_hidden ? graph_detail::pilot : graph_detail::compute_warp;
    Graph graph = graph_detail::hybrid_graph(layout);
    if (model == "random") graph_detail::rewire(graph, seed);
    return graph;
}

}  // namespace shd
