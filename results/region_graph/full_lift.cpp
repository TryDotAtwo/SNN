// Verify the binary undirected projection of the portal-fanout neuron graph.
// No expanded cross-region adjacency is needed. Distances use exact ROI BFS.
#include "../../region_matched.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace {
using region_graph::Graph;
using region_graph::roi_count;
using region_graph::community_count;

int cell_index(int row, int column) {
    const int lane = 4 * (row % 8) + column / 2;
    const int slot = 2 * (row / 8) + column % 2;
    return 32 * slot + lane;
}

struct Vertex {
    int neighbors = 0;
    int triangles = 0;
    int portal_neighbors = 0;
    bool portal = false;
};

struct Local {
    std::vector<Vertex> vertices;
    int edges = 0;
    int portal_edges = 0;
    int ordinary_without_local_portal = 0;
    bool strong = false;
};

Local make_local(int tiles, int groups, int portals, int fanin, int cuda_inputs, int clique) {
    const int tensor_n = 128 * tiles, n = tensor_n + 32 * groups;
    const auto is_portal = [=](int v) { return v >= tensor_n && v < tensor_n + portals; };
    std::vector<std::vector<int>> dir(n), reverse(n), neighbors(n);
    auto add = [&](int source, int target) {
        dir[source].push_back(target);
        reverse[target].push_back(source);
        neighbors[source].push_back(target);
        neighbors[target].push_back(source);
    };
    for (int tile = 0; tile < tiles; ++tile) {
        const int source_tile = (tile + 1) % tiles;
        for (int r = 0; r < 16; ++r) for (int col = 0; col < 8; ++col) {
            const int dst = 128 * tile + cell_index(r,col);
            for (int k = 0; k < 16; ++k)
                if ((k - r + 16) % 16 < fanin) {
                    const int src = 128 * source_tile + cell_index(8 * (k/8) + col, k % 8);
                    add(src,dst);
                }
        }
    }
    for (int group = 0; group < groups; ++group) for (int lane = 0; lane < 32; ++lane) {
        const int src = 32 * group + lane;
        const int next = (src + 128) % tensor_n;
        const int cuda = tensor_n + src;
        add(src, cuda);
        if (cuda_inputs == 2) add(next, cuda);
        add(cuda, src);
    }
    for (int a = 0; a < clique; ++a) for (int b = 0; b < clique; ++b) {
        if (a != b) add(tensor_n + a,tensor_n + b);
    }

    Local result;
    const auto reachable = [&](const auto& adjacency) {
        std::vector<int> queue{0};
        std::vector<bool> seen(n);
        seen[0] = true;
        for (std::size_t i = 0; i < queue.size(); ++i)
            for (const int v : adjacency[queue[i]]) if (!seen[v]) {
                seen[v] = true;
                queue.push_back(v);
            }
        return static_cast<int>(queue.size()) == n;
    };
    result.strong = reachable(dir) && reachable(reverse);

    for (auto& row : neighbors) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    for (int v = 0; v < n; ++v) {
        Vertex data;
        data.portal = is_portal(v);
        const auto& row = neighbors[v];
        data.neighbors = static_cast<int>(row.size());
        result.edges += data.neighbors;
        for (auto pos = row.begin(); pos != row.end(); ++pos) {
            data.portal_neighbors += is_portal(*pos);
            const auto& adjacent_to_pos = neighbors[*pos];
            for (auto next = pos + 1; next != row.end(); ++next) {
                data.triangles += std::binary_search(adjacent_to_pos.begin(),adjacent_to_pos.end(),*next);
            }
        }
        if (data.portal) result.portal_edges += data.portal_neighbors;
        if (!data.portal && data.portal_neighbors == 0) ++result.ordinary_without_local_portal;
        result.vertices.push_back(data);
    }
    result.edges /= 2;
    result.portal_edges /= 2;
    return result;
}

struct Regional {
    std::vector<std::uint8_t> distances = std::vector<std::uint8_t>(roi_count * roi_count);
    std::array<int, roi_count> distances_sum{};
    std::array<std::vector<std::pair<int,int>>, roi_count> triangles;
    std::vector<std::vector<bool>> adjacent =
        std::vector<std::vector<bool>>(roi_count, std::vector<bool>(roi_count));
    double mean_clustering = 0;
    double mean_distance = 0;

    explicit Regional(const Graph& graph) {
        std::array<int, roi_count> queue{};
        long long sum = 0;
        for (int u = 0; u < roi_count; ++u) {
            auto* d = distances.data() + u * roi_count;
            std::fill_n(d,roi_count,UINT8_MAX);
            d[u] = 0;
            queue[0] = u;
            int tail = 1;
            for (int head = 0; head < tail; ++head)
                for (int v : graph.neighbors[queue[head]]) {
                    if (d[v] != UINT8_MAX) continue;
                    d[v] = d[queue[head]] + 1;
                    distances_sum[u] += d[v];
                    queue[tail++] = v;
                }
            if (tail != roi_count) throw std::runtime_error("disconnected ROI graph");
            sum += distances_sum[u];
            for (const int v : graph.neighbors[u]) adjacent[u][v] = true;
        }
        for (int u = 0; u < roi_count; ++u) {
            const auto& nbr = graph.neighbors[u];
            for (auto i = nbr.begin(); i != nbr.end(); ++i) {
                for (auto j = i + 1; j != nbr.end(); ++j)
                    if (adjacent[*i][*j]) triangles[u].emplace_back(*i,*j);
            }
            if (nbr.size() >= 2)
                mean_clustering += 2.0 * triangles[u].size() / (nbr.size() * (nbr.size() - 1));
        }
        mean_clustering /= roi_count;
        mean_distance = double(sum) / (roi_count * (roi_count - 1));
    }
};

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
        for (auto volume : sides) {
            const double fraction = double(volume) / (2 * edges);
            result -= fraction * fraction;
        }
        return result;
    }
};

void measure(const Graph& graph, const Regional& region, int p, int fanin, int cuda_inputs, int clique) {
    std::map<std::pair<int,int>,Local> cache;
    std::array<const Local*,roi_count> local{};
    long long neurons = 0, distance_sum = 0, region_only_distance_sum = 0;
    int local_sccs = 0;
    double clustering_sum = 0;
    Modularity neuron_mod, region_mod;
    for (int u = 0; u < roi_count; ++u) {
        const auto key = std::pair{graph.tensor_tiles[u],graph.cuda_groups[u]};
        auto it = cache.find(key);
        if (it == cache.end())
            it = cache.emplace(key,make_local(key.first,key.second,p,fanin,cuda_inputs,clique)).first;
        local[u] = &it->second;
    }
    for (int u = 0; u < roi_count; ++u) {
        const int n = graph.size[u], comm = graph.community[u];
        const auto& self = *local[u];
        neurons += n;
        local_sccs += self.strong;
        neuron_mod.add(comm,comm,self.edges);
        // Any two cells in a ROI share an adjacent ROI's portal. Their
        // distance is two, reduced to one for each local edge.
        distance_sum += static_cast<long long>(n) * (n - 1) - self.edges;

        const auto& nbr = graph.neighbors[u];
        long long ordinary_external = 0, portal_external = 0;
        long long ordinary_external_edges = 0, portal_external_edges = 0;
        for (const int v : nbr) {
            const int m = graph.size[v];
            ordinary_external += p;
            portal_external += m;
            ordinary_external_edges += local[v]->portal_edges;
            portal_external_edges += local[v]->edges;
            if (v <= u) continue;
            const long long one = static_cast<long long>(p) * (n + m - p);
            neuron_mod.add(comm,graph.community[v],one);
            region_mod.add(comm,graph.community[v],1);
        }
        for (const auto& [a,b] : region.triangles[u]) {
            ordinary_external_edges += p * p;
            portal_external_edges += p * (graph.size[a] + graph.size[b] - p);
        }
        for (const auto& vertex : self.vertices) {
            const long long external = vertex.portal ? portal_external : ordinary_external;
            const long long degree = vertex.neighbors + external;
            if (degree < 2) continue;
            // A local portal sees all its neighbor's neighbors in the external
            // regions. A local ordinary cell sees only their portals.
            const long long bridging = vertex.portal
                ? vertex.portal_neighbors * portal_external
                  + (vertex.neighbors - vertex.portal_neighbors) * ordinary_external
                : vertex.neighbors * ordinary_external;
            const long long triangles = vertex.triangles + bridging
                + (vertex.portal ? portal_external_edges : ordinary_external_edges);
            clustering_sum += 2.0 * triangles / (degree * (degree - 1));
        }
        for (int v = u + 1; v < roi_count; ++v) {
            const int m = graph.size[v];
            const int d = region.distances[u * roi_count + v];
            const long long contribution = static_cast<long long>(n) * m * d;
            region_only_distance_sum += contribution;
            distance_sum += contribution;
            // For d >= 2 a shortest ROI path lifts by using portals at
            // every intermediate ROI. For d == 1, two ordinary endpoints
            // need either a common ROI or a local portal to reach in two.
            // The remaining pairs take three hops via both ROIs' portals.
            if (d != 1) continue;
            bool common = false;
            for (const int w : nbr) if (region.adjacent[v][w]) {
                common = true;
                break;
            }
            distance_sum += static_cast<long long>(n - p) * (m - p);
            if (!common)
                distance_sum += static_cast<long long>(self.ordinary_without_local_portal)
                    * local[v]->ordinary_without_local_portal;
        }
    }
    const long long pairs = neurons * (neurons - 1) / 2;
    constexpr int neurons_per_warp = region_graph::tensor_tiles_per_warp * region_graph::tensor_tile_cells
        + region_graph::cuda_groups_per_warp * region_graph::cuda_group_cells;
    if (neurons != static_cast<long long>(region_graph::compute_warp_count) * neurons_per_warp)
        throw std::runtime_error("unexpected neuron count for compute shape");
    if (local_sccs != roi_count) throw std::runtime_error("disconnected directed local graph");
    const double neuron_q = neuron_mod.q();
    const double neuron_c = clustering_sum / neurons;
    const double neuron_l = double(distance_sum) / pairs;
    const auto matches = [](double q, double c, double l) {
        return std::lround(100 * q) == 26 && std::lround(100 * c) == 47 && std::lround(100 * l) == 307;
    };
    std::printf("%d,%d,%d,%d,%lld,%lld,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f\n",
                p,fanin,cuda_inputs,clique,neurons,neuron_mod.edges,local_sccs,
                region_mod.q(),region.mean_clustering,region.mean_distance,
                neuron_q,neuron_c,neuron_l,double(region_only_distance_sum) / pairs);
    if (!matches(region_mod.q(), region.mean_clustering, region.mean_distance)
        || !matches(neuron_q, neuron_c, neuron_l)) {
        throw std::runtime_error("Q, C or L falls outside the target rounding interval");
    }
}
}  // namespace

int main() try {
    const auto graph = region_graph::build_matched();
    const Regional region(graph);
    std::puts("portals,tensor_fanin,cuda_inputs,portal_clique,neurons,edges,local_SCCs,Q_ROI,C_ROI,L_ROI,Q_full,C_full,L_full,L_weighted_ROI");
    measure(graph, region, region_graph::matched_portal_lanes,
            region_graph::matched_tensor_fanin, region_graph::matched_cuda_inputs,
            region_graph::matched_local_portal_clique);
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return EXIT_FAILURE;
}
