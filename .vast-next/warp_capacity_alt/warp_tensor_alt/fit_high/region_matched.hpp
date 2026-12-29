#pragma once

#include "region_graph.hpp"
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace region_graph {

inline constexpr int matched_portal_lanes = 30;
inline constexpr int matched_tensor_fanin = 16;
inline constexpr int matched_cuda_inputs = 2;
inline constexpr int matched_local_portal_clique = 0;

namespace matched_detail {

inline void add_shortcuts(Graph& graph) {
    std::uint32_t random_state = 20261203;
    constexpr int shortcut_count = 12;
    for (int added = 0; added < shortcut_count;) {
        const int a = sample_roi(random_state);
        const int b = sample_roi(random_state);
        auto& from = graph.neighbors[a];
        auto& to = graph.neighbors[b];
        const auto place = std::lower_bound(from.begin(), from.end(), b);
        if (a == b || (place != from.end() && *place == b)) continue;
        from.insert(place, b);
        to.insert(std::lower_bound(to.begin(), to.end(), a), a);
        ++added;
    }
}

inline std::array<int, roi_count> distance_sums(const Graph& graph) {
    std::array<int, roi_count> sums{}, distance, queue;
    for (int u = 0; u < roi_count; ++u) {
        distance.fill(-1);
        distance[u] = 0;
        queue[0] = u;
        int tail = 1;
        for (int head = 0; head < tail; ++head) {
            const int v = queue[head];
            for (const int w : graph.neighbors[v]) {
                if (distance[w] >= 0) continue;
                distance[w] = distance[v] + 1;
                sums[u] += distance[w];
                queue[tail++] = w;
            }
        }
        if (tail != roi_count) throw std::logic_error("disconnected ROI graph");
    }
    return sums;
}

inline void place_by_closeness(Graph& graph) {
    // Give the larger neuron populations to the better connected vertices
    // within each CTA. The CTA partition and ROI adjacency stay isomorphic.
    const auto sums = distance_sums(graph);
    const auto old = graph;
    std::array<int, roi_count> physical_to_roi{}, roi_to_physical{};
    for (int block = 0; block < block_count; ++block) {
        const int start = graph.block_roi_start[block];
        const int end = graph.block_roi_start[block + 1];
        std::vector<int> logical(end - start), physical(end - start);
        std::iota(logical.begin(), logical.end(), start);
        std::iota(physical.begin(), physical.end(), start);
        std::stable_sort(logical.begin(), logical.end(), [&](int a, int b) {
            return sums[a] < sums[b];
        });
        std::stable_sort(physical.begin(), physical.end(), [&](int a, int b) {
            return graph.size[a] > graph.size[b];
        });
        for (std::size_t i = 0; i < logical.size(); ++i) {
            physical_to_roi[physical[i]] = logical[i];
            roi_to_physical[logical[i]] = physical[i];
        }
    }
    for (int u = 0; u < roi_count; ++u) {
        const int logical = physical_to_roi[u];
        graph.community[u] = old.community[logical];
        graph.neighbors[u] = old.neighbors[logical];
        for (int& v : graph.neighbors[u]) v = roi_to_physical[v];
        std::sort(graph.neighbors[u].begin(), graph.neighbors[u].end());
    }
}

struct Modularity {
    std::array<long long, community_count> sides{};
    long long edges = 0;
    long long internal = 0;

    void add(int source, int dest, long long count) {
        edges += count;
        if (source == dest) internal += count;
        sides[source] += count;
        sides[dest] += count;
    }

    double q() const {
        double result = double(internal) / edges;
        for (const auto volume : sides) {
            const double fraction = double(volume) / (2 * edges);
            result -= fraction * fraction;
        }
        return result;
    }
};

struct LabelSwap {
    std::array<std::vector<std::pair<int, long long>>, roi_count> weights;
    std::array<long long, roi_count> degree{};
    const std::array<int, roi_count>& labels;
    Modularity mod;

    LabelSwap(const Graph& graph, bool lifted) : labels(graph.community) {
        for (int u = 0; u < roi_count; ++u) {
            // All synapses within a ROI are within its assigned community.
            const long long local = lifted
                ? graph.tensor_tiles[u] * tensor_tile_cells * matched_tensor_fanin
                  + graph.cuda_groups[u] * cuda_group_cells * matched_cuda_inputs : 0;
            degree[u] += 2 * local;
            mod.add(labels[u], labels[u], local);
            for (const int v : graph.neighbors[u]) {
                const long long weight = lifted ? matched_portal_lanes
                    * (graph.size[u] + graph.size[v] - matched_portal_lanes) : 1;
                weights[u].emplace_back(v, weight);
                degree[u] += weight;
                if (u < v) mod.add(labels[u], labels[v], weight);
            }
        }
    }

    struct Change { long long internal, volume; };

    Change delta(int u, int v) const {
        const int a = labels[u], b = labels[v];
        long long gained = 0;
        for (const auto& [x, weight] : weights[u]) if (x != v)
            gained += (int(labels[x] == b) - int(labels[x] == a)) * weight;
        for (const auto& [x, weight] : weights[v]) if (x != u)
            gained += (int(labels[x] == a) - int(labels[x] == b)) * weight;
        return {gained, degree[v] - degree[u]};
    }

    double delta_q(int u, int v, const Change& change) const {
        const auto a = mod.sides[labels[u]], b = mod.sides[labels[v]];
        const double x = change.volume;
        return double(change.internal) / mod.edges
            - x * (a - b + x) / (2.0 * mod.edges * mod.edges);
    }

    void accept(int u, int v, const Change& change) {
        mod.internal += change.internal;
        mod.sides[labels[u]] += change.volume;
        mod.sides[labels[v]] -= change.volume;
    }
};

inline void fit_communities(Graph& graph) {
    // Label exchanges preserve the ROI count in each of the 66 communities.
    // They change Q at both scales without changing the execution graph.
    LabelSwap regional(graph, false), full(graph, true);
    std::uint32_t random_state = 10717;
    const auto loss = [](double regional_q, double full_q) {
        const double r = regional_q - .2560;
        const double f = full_q - .2635;
        return r * r + f * f;
    };
    double r = regional.mod.q(), f = full.mod.q();
    for (int step = 0; step < 1'000'000; ++step) {
        const int a = sample_roi(random_state);
        const int b = sample_roi(random_state);
        if (graph.community[a] == graph.community[b]) continue;
        const auto rc = regional.delta(a, b), fc = full.delta(a, b);
        const double rr = r + regional.delta_q(a, b, rc);
        const double ff = f + full.delta_q(a, b, fc);
        if (loss(rr, ff) >= loss(r, f)) continue;
        regional.accept(a, b, rc);
        full.accept(a, b, fc);
        std::swap(graph.community[a], graph.community[b]);
        r = rr;
        f = ff;
        if (.2555 <= r && r <= .258 && .261 <= f && f <= .2645) return;
    }
    throw std::logic_error("matched graph community fit did not converge");
}

inline void assign_warp(Graph& graph, int warp, int regions, int& roi) {
    graph.warp_roi_start[warp] = roi;
    const int tiles = tensor_tiles_per_warp / regions;
    const int paired_groups = cuda_groups_per_warp / 2 / regions;
    int cuda_first = 0;
    for (int region = 0; region < regions; ++region, ++roi) {
        const int groups = region + 1 == regions
            ? cuda_groups_per_warp - cuda_first : 2 * paired_groups;
        graph.warp[roi] = warp;
        graph.cuda_first[roi] = cuda_first;
        graph.cuda_groups[roi] = groups;
        graph.tensor_first[roi] = region * tiles;
        graph.tensor_tiles[roi] = tiles + (region + 1 == regions ? tensor_tiles_per_warp % regions : 0);
        graph.size[roi] = groups * cuda_group_cells + graph.tensor_tiles[roi] * tensor_tile_cells;
        cuda_first += groups;
    }
}

inline void repack_compute_warps(Graph& graph) {
    // Keep the logical ROI IDs, fitted community labels and physical CTA cut.
    // Only the neuron populations and contiguous ROI ownership per warp move.
    // Bit i identifies a triple in warp i. For W11 the positions were fitted
    // jointly using full-neuron modularity and exact population-weighted paths.
    constexpr std::array<unsigned, block_count> triples_w11{
         193,   19,    7, 1537,    7, 1281,   35, 1537,  385,    7,
        1537,  577, 1281, 1552, 1281,    7, 1537,    7, 1537, 1537,
         276, 1537, 1537,    7, 1537,   37, 1537,    7,    7,   25,
        1537, 1537,  769,  321,  641, 1281, 1537, 1537, 1536, 1536,
    };
    for (int block = 0; block < block_count; ++block) {
        int roi = graph.block_roi_start[block];
        const int end = graph.block_roi_start[block + 1];
        const int triples = end - roi - 2 * compute_warps_per_block;
        const unsigned triple_mask = compute_warps_per_block == 11
            ? triples_w11[block] : (1u << triples) - 1;
        for (int slot = 0; slot < compute_warps_per_block; ++slot) {
            const int warp = block * compute_warps_per_block + slot;
            const int regions = 2 + static_cast<int>((triple_mask >> slot) & 1u);
            if (roi + regions > end) throw std::logic_error("compute warp layout overfills CTA");
            assign_warp(graph, warp, regions, roi);
        }
        if (roi != end) throw std::logic_error("compute warp layout leaves unassigned ROI");
    }
    graph.warp_roi_start[compute_warp_count] = roi_count;
}

inline std::string_view capacity_recipe(int block) {
    if constexpr (tensor_tiles_per_warp == 16 && cuda_groups_per_warp == 10) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "13131312331", "12222222222", "32131313131", "22222222222", "12222222222", "13333111312", "22222222222", "13131313312", "12222222222", "22222222222", "31111231333", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "33311131312", "22222222222", "12222222222", "12313131331", "22222222222", "13131313131", "22222222222", "22222222222", "12222222222", "22222222222", "13131233131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "13131331312", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 16 && cuda_groups_per_warp == 12) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "11132133331", "12222222222", "32131313131", "22222222222", "12222222222", "13333111312", "22222222222", "13131313312", "12222222222", "22222222222", "31111231333", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "33311131312", "22222222222", "12222222222", "12313131331", "22222222222", "13131313131", "22222222222", "22222222222", "12222222222", "22222222222", "21313133131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "13131331231", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 16 && cuda_groups_per_warp == 8) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "11132133331", "12222222222", "32131313131", "22222222222", "12222222222", "13333111312", "22222222222", "13131313312", "12222222222", "22222222222", "31111231333", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "33311131312", "22222222222", "12222222222", "12313131331", "22222222222", "13131313131", "22222222222", "22222222222", "12222222222", "22222222222", "21313133131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "13131331312", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 17 && cuda_groups_per_warp == 8) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "31313311131", "22222222222", "13131312331", "12222222222", "22222222222", "33121131313", "12222222222", "13333112131", "22222222222", "22222222222", "12222222222", "22222222222", "31111231333", "12222222222", "32331113131", "22222222222", "12222222222", "13131312331", "22222222222", "21113131333", "12222222222", "22222222222", "31313113123", "12222222222", "13213131331", "22222222222", "12222222222", "22222222222", "22222222222", "31331113131", "22222222222", "21313133131", "22222222222", "12222222222", "21113131333", "22222222222", "31311313131", "22222222222", "22222222222", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 18 && cuda_groups_per_warp == 8) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "31313311131", "22222222222", "13131312331", "12222222222", "22222222222", "33112131313", "12222222222", "13123313131", "22222222222", "22222222222", "12222222222", "22222222222", "31131313123", "12222222222", "32331113131", "22222222222", "12222222222", "13131312331", "22222222222", "21113131333", "12222222222", "22222222222", "31313113132", "12222222222", "13213131331", "22222222222", "12222222222", "22222222222", "22222222222", "31331113131", "22222222222", "21313133131", "22222222222", "12222222222", "21113131333", "22222222222", "31311313131", "22222222222", "22222222222", "31313133111", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 13 && cuda_groups_per_warp == 12) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "13131312331", "12222222222", "22222222222", "22222222222", "12222222222", "13123313131", "22222222222", "22222222222", "12222222222", "22222222222", "31131313123", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "22222222222", "22222222222", "12222222222", "12313131331", "22222222222", "12222222222", "22222222222", "22222222222", "12222222222", "22222222222", "13123133131", "22222222222", "12222222222", "22222222222", "22222222222", "23311111233", "22222222222", "22222222222", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 14 && cuda_groups_per_warp == 10) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31111313331", "22222222222", "22222222222", "12222222222", "22222222222", "11132133331", "12222222222", "32131313131", "22222222222", "12222222222", "13333111312", "22222222222", "13131313312", "12222222222", "22222222222", "31111231333", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "33311131231", "22222222222", "12222222222", "12313131331", "22222222222", "13131313131", "22222222222", "22222222222", "12222222222", "22222222222", "13131233131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "13131331312", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 14 && cuda_groups_per_warp == 8) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "11132133331", "12222222222", "32131313131", "22222222222", "12222222222", "13333111312", "22222222222", "13131313312", "12222222222", "22222222222", "31111231333", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "33311131312", "22222222222", "12222222222", "12313131331", "22222222222", "11131313133", "22222222222", "22222222222", "12222222222", "22222222222", "13132133131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "13131331312", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 15 && cuda_groups_per_warp == 10) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "13131312331", "12222222222", "22222222222", "22222222222", "12222222222", "13123313131", "22222222222", "22222222222", "12222222222", "22222222222", "31131313123", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "22222222222", "22222222222", "12222222222", "12312313312", "22222222222", "12222222222", "22222222222", "22222222222", "12222222222", "22222222222", "12313133131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "22222222222", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    if constexpr (tensor_tiles_per_warp == 15 && cuda_groups_per_warp == 12) {
        constexpr std::array<std::string_view, compute_block_count> shapes = { "31131313131", "22222222222", "22222222222", "12222222222", "22222222222", "13131312331", "12222222222", "22222222222", "22222222222", "12222222222", "13123313131", "22222222222", "22222222222", "12222222222", "22222222222", "31131313123", "12222222222", "32331113131", "22222222222", "12222222222", "22222222222", "22222222222", "21113131333", "12222222222", "22222222222", "22222222222", "12222222222", "12313131331", "22222222222", "12222222222", "22222222222", "22222222222", "12222222222", "22222222222", "21313133131", "22222222222", "12222222222", "22222222222", "22222222222", "31311313131", "22222222222", "22222222222", "12222222222", "22222222222", "23131313311", "22222222222" };
        return shapes[block];
    }
    return {};
}

inline void repack_desktop(Graph& graph) {
    // The fitted CTAs give the required neuron-scale path length and modularity.
    // Each digit is a warp's ROI count. The other CTAs use balanced populations.
    using Recipe = std::pair<int, std::string_view>;
    constexpr std::array<Recipe, 10> w11{{
        { 0, "31131313131"}, { 5, "13131312331"}, {10, "13333111312"},
        {15, "31111231333"}, {17, "32331113131"}, {22, "21113131333"},
        {27, "12313131331"}, {34, "21313133131"}, {39, "31311313131"},
        {44, "23131313311"},
    }};
    constexpr std::array<Recipe, 10> w10{{
        { 4, "3333331111"}, { 9, "3331112313"}, {16, "3311313123"},
        {21, "1131313333"}, {26, "3333311112"}, {28, "1131333331"},
        {33, "3131331313"}, {38, "3213131233"}, {43, "2313133312"},
        {45, "1131313333"},
    }};
    const auto& recipes = compute_warps_per_block == 11 ? w11 : w10;
    for (int block = 0; block < compute_block_count; ++block) {
        const int first = block * roi_count / compute_block_count;
        const int end = (block + 1) * roi_count / compute_block_count;
        graph.block_roi_start[block] = first;
        std::fill(graph.block.begin() + first, graph.block.begin() + end, block);
        const int excess = end - first - 2 * compute_warps_per_block;
        const auto layout = std::find_if(recipes.begin(), recipes.end(), [=](const Recipe& recipe) {
            return recipe.first == block;
        });
        int roi = first;
        for (int slot = 0; slot < compute_warps_per_block; ++slot) {
            const auto fitted = capacity_recipe(block);
            const int regions = !fitted.empty() ? fitted[slot] - '0' : layout == recipes.end() ? 2 + (slot < excess) - (slot < -excess)
                                                        : layout->second[slot] - '0';
            assign_warp(graph, block * compute_warps_per_block + slot, regions, roi);
        }
        if (roi != end) throw std::logic_error("desktop CTA ROI layout does not fit");
    }
    graph.block_roi_start[compute_block_count] = roi_count;
    graph.warp_roi_start[compute_warp_count] = roi_count;
}

} // namespace matched_detail

inline Graph build_matched() {
    auto graph = build();
    matched_detail::add_shortcuts(graph);
    matched_detail::place_by_closeness(graph);
    matched_detail::fit_communities(graph);
    if constexpr (desktop_layout)
        matched_detail::repack_desktop(graph);
    else if constexpr (compute_warps_per_block != warps_per_block)
        matched_detail::repack_compute_warps(graph);
    return graph;
}

} // namespace region_graph



