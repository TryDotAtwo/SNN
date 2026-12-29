#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

// Binary, undirected projection. Each block is an identical copy of the
// verified local topology. The seed changes weights, all of which are nonzero.
inline int measure_global_geometry(const std::vector<std::vector<int>>& block_arcs,
                                   int blocks, int source_first, int target_first,
                                   int lanes, int samples) {
    const int n = static_cast<int>(block_arcs.size());
    if (blocks < 4 || samples < 2 || samples > n || source_first < 0 ||
        source_first + lanes > target_first || target_first + lanes > n)
        throw std::invalid_argument("invalid block ring");
    std::vector<std::vector<int>> neighbors(n);
    for (int u = 0; u < n; ++u) {
        for (int v : block_arcs[u]) if (v != u) {
            neighbors[u].push_back(v);
            neighbors[v].push_back(u);
        }
    }
    for (auto& row : neighbors) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    double clustering_sum = 0;
    long long local_ends = 0;
    std::vector<int> relative_edges, row_start;
    for (int u = 0; u < n; ++u) {
        const auto& row = neighbors[u];
        const bool sends = u >= source_first && u < source_first + lanes;
        const bool receives = u >= target_first && u < target_first + lanes;
        const int degree = static_cast<int>(row.size()) + sends + receives;
        local_ends += row.size();
        row_start.push_back(static_cast<int>(relative_edges.size()));
        int links = 0;
        for (auto it = row.begin(); it != row.end(); ++it) {
            relative_edges.push_back(*it - u);
            const auto& adj = neighbors[*it];
            for (auto other = it + 1; other != row.end(); ++other)
                links += std::binary_search(adj.begin(), adj.end(), *other);
        }
        // Global edges form a matching between distinct portal cells; none
        // participates in a triangle. They still count in the degree.
        if (degree >= 2) clustering_sum += 2.0 * links / (degree * (degree - 1));
        if (sends) relative_edges.push_back(n + target_first - source_first);
        if (receives) relative_edges.push_back(-n + source_first - target_first);
    }
    row_start.push_back(static_cast<int>(relative_edges.size()));
    const int total = blocks * n;
    const auto local_edges = local_ends / 2;
    // The prescribed partition has one community per CTA, with equal volume.
    const double q = double(local_edges) / (local_edges + lanes) - 1.0 / blocks;
    std::vector<int> sources(n), queue(total), levels(total);
    std::iota(sources.begin(), sources.end(), 0);
    std::mt19937 rng(20261203);
    std::shuffle(sources.begin(), sources.end(), rng);
    std::vector<double> means;
    for (int s = 0; s < samples; ++s) {
        // By rotational symmetry, a uniform source in block 0 is equivalent
        // to a uniform source on the full graph for this distance statistic.
        std::fill(levels.begin(), levels.end(), -1);
        levels[sources[s]] = 0;
        queue[0] = sources[s];
        int tail = 1;
        long long sum = 0;
        for (int head = 0; head < tail; ++head) {
            const int u = queue[head], cell = u % n;
            for (int i = row_start[cell]; i < row_start[cell+1]; ++i) {
                int v = u + relative_edges[i];
                if (v < 0) v += total;
                if (v >= total) v -= total;
                if (levels[v] >= 0) continue;
                levels[v] = levels[u] + 1;
                sum += levels[v];
                queue[tail++] = v;
            }
        }
        if (tail != total) throw std::runtime_error("disconnected undirected network");
        means.push_back(double(sum) / (total - 1));
    }
    const double mean = std::accumulate(means.begin(), means.end(), 0.0) / samples;
    double ss = 0;
    for (double m : means) ss += (m - mean) * (m - mean);
    const double se = std::sqrt(ss / (samples * (samples - 1)) * (1.0 - double(samples) / n));
    std::puts("blocks,neurons,undirected_edges,Q_by_block,C_mean_local,L_mean_sample,L_sample_SE,BFS_sources,destinations_per_source");
    std::printf("%d,%d,%lld,%.8f,%.8f,%.6f,%.6f,%d,%d\n", blocks, total,
                (local_edges + lanes) * blocks, q, clustering_sum / n, mean, se, samples, total - 1);
    return 0;
}
