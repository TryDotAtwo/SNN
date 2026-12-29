#include "../../region_graph.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace {

using namespace region_graph;

struct Metrics {
    std::array<std::uint64_t, 3> pair_counts{};
    std::uint64_t links = 0, same_community = 0, ordered_distance_sum = 0;
    std::array<int, warp_count> distant_sources{};
    std::array<int, warp_count> block_sources{};
    int diameter = 0;
    double modularity = 0, mean_clustering = 0, mean_distance = 0;
};

Metrics audit(const Graph& graph) {
    Metrics metrics;
    std::array<int, community_count> degree_by_community{};
    std::array<int, warp_count> tensor_counts{}, cuda_counts{};
    for (int roi = 0; roi < roi_count; ++roi) {
        const auto& row = graph.neighbors[roi];
        const int degree = static_cast<int>(row.size());
        degree_by_community[graph.community[roi]] += degree;
        tensor_counts[graph.warp[roi]] += graph.tensor_tiles[roi];
        cuda_counts[graph.warp[roi]] += graph.cuda_groups[roi];
        int linked_neighbors = 0;
        for (auto neighbor = row.begin(); neighbor != row.end(); ++neighbor) {
            const auto& other = graph.neighbors[*neighbor];
            if (*neighbor == roi || !std::binary_search(other.begin(), other.end(), roi))
                throw std::runtime_error("invalid undirected adjacency");
            if (*neighbor > roi) {
                ++metrics.links;
                metrics.same_community += graph.community[roi] == graph.community[*neighbor];
                const int scope = graph.warp[roi] == graph.warp[*neighbor] ? 0
                    : (graph.block[roi] == graph.block[*neighbor] ? 1 : 2);
                ++metrics.pair_counts[scope];
            }
            for (auto rhs = neighbor + 1; rhs != row.end(); ++rhs)
                linked_neighbors += std::binary_search(other.begin(), other.end(), *rhs);
        }
        if (degree >= 2) metrics.mean_clustering += 2.0 * linked_neighbors / (degree * (degree - 1));
    }
    for (int warp = 0; warp < warp_count; ++warp) {
        if (tensor_counts[warp] != tensor_tiles_per_warp || cuda_counts[warp] != cuda_groups_per_warp)
            throw std::runtime_error("invalid per-warp cell placement");
        std::array<bool, roi_count> remote{}, in_block{};
        for (int roi = graph.warp_roi_start[warp]; roi < graph.warp_roi_start[warp + 1]; ++roi) {
            for (int src : graph.neighbors[roi]) {
                if (graph.block[roi] != graph.block[src]) remote[src] = true;
                else if (graph.warp[roi] != graph.warp[src]) in_block[src] = true;
            }
        }
        metrics.distant_sources[warp] = std::count(remote.begin(), remote.end(), true);
        metrics.block_sources[warp] = std::count(in_block.begin(), in_block.end(), true);
    }

    std::array<int, roi_count> queue{}, distance{};
    for (int source = 0; source < roi_count; ++source) {
        distance.fill(-1);
        distance[source] = 0;
        queue[0] = source;
        int tail = 1;
        for (int head = 0; head < tail; ++head) {
            const int v = queue[head];
            for (int next : graph.neighbors[v]) {
                if (distance[next] >= 0) continue;
                distance[next] = distance[v] + 1;
                metrics.ordered_distance_sum += distance[next];
                metrics.diameter = std::max(metrics.diameter, distance[next]);
                queue[tail++] = next;
            }
        }
        if (tail != roi_count) throw std::runtime_error("disconnected region graph");
    }
    metrics.mean_distance = static_cast<double>(metrics.ordered_distance_sum) / (roi_count * (roi_count - 1));
    metrics.mean_clustering /= roi_count;
    metrics.modularity = static_cast<double>(metrics.same_community) / metrics.links;
    for (int degree : degree_by_community) {
        const double volume = degree / (2.0 * metrics.links);
        metrics.modularity -= volume * volume;
    }
    return metrics;
}

void print_metrics(const Graph& graph, const Metrics& metrics) {
    const int neurons = std::accumulate(graph.size.begin(), graph.size.end(), 0);
    const int far_total = std::accumulate(metrics.distant_sources.begin(), metrics.distant_sources.end(), 0);
    const int local_total = std::accumulate(metrics.block_sources.begin(), metrics.block_sources.end(), 0);
    const auto& tiers = metrics.pair_counts;
    std::puts("seed,roi_count,communities,warps,blocks,neurons,edges,same_community_edges,"
              "in_warp_edges,between_warps_edges,between_blocks_edges,ordered_distance_sum,diameter,Q,C,L,"
              "mean_remote_source_rois,max_remote_source_rois,mean_shared_source_rois,max_shared_source_rois");
    std::printf("%u,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%d,%.15g,%.15g,%.15g,%.9g,%d,%.9g,%d\n",
                seed, roi_count, community_count, warp_count, block_count, neurons,
                static_cast<unsigned long long>(metrics.links), static_cast<unsigned long long>(metrics.same_community),
                static_cast<unsigned long long>(tiers[0]), static_cast<unsigned long long>(tiers[1]),
                static_cast<unsigned long long>(tiers[2]), static_cast<unsigned long long>(metrics.ordered_distance_sum),
                metrics.diameter, metrics.modularity, metrics.mean_clustering, metrics.mean_distance,
                static_cast<double>(far_total) / warp_count,
                *std::max_element(metrics.distant_sources.begin(), metrics.distant_sources.end()),
                static_cast<double>(local_total) / warp_count,
                *std::max_element(metrics.block_sources.begin(), metrics.block_sources.end()));
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: region-audit metrics|edges|layout|warps");
    const Graph graph = build();
    if (std::strcmp(argv[1], "metrics") == 0) {
        const auto metrics = audit(graph);
        if (std::lround(100 * metrics.modularity) != 26 ||
            std::lround(100 * metrics.mean_clustering) != 47 ||
            std::lround(100 * metrics.mean_distance) != 307)
            throw std::runtime_error("Q, C, or L outside the target rounding interval");
        print_metrics(graph, metrics);
    } else if (std::strcmp(argv[1], "edges") == 0) {
        std::puts("roi_a,roi_b");
        for (int roi = 0; roi < roi_count; ++roi)
            for (int other : graph.neighbors[roi])
                if (roi < other) std::printf("%d,%d\n", roi, other);
    } else if (std::strcmp(argv[1], "layout") == 0) {
        std::puts("roi,community,block,warp,cuda_first,cuda_groups,tensor_first,tensor_tiles,neurons");
        for (int roi = 0; roi < roi_count; ++roi)
            std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d\n", roi, graph.community[roi], graph.block[roi],
                        graph.warp[roi], graph.cuda_first[roi], graph.cuda_groups[roi],
                        graph.tensor_first[roi], graph.tensor_tiles[roi], graph.size[roi]);
    } else if (std::strcmp(argv[1], "warps") == 0) {
        const auto metrics = audit(graph);
        std::puts("warp,block,roi_from,roi_count,remote_sources,shared_sources");
        for (int warp = 0; warp < warp_count; ++warp)
            std::printf("%d,%d,%d,%d,%d,%d\n", warp, warp / warps_per_block, graph.warp_roi_start[warp],
                        graph.warp_roi_start[warp + 1] - graph.warp_roi_start[warp],
                        metrics.distant_sources[warp], metrics.block_sources[warp]);
    } else {
        throw std::runtime_error("unknown audit command");
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
