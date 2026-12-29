#define main audit_main
#include "full_lift.cpp"
#undef main

#include <limits>

namespace {
using namespace region_graph;
constexpr int expected_warps = compute_warps_per_block;
constexpr int bands = max_regions_per_block;
using Recipe = std::array<unsigned char, expected_warps>;
using Recipes = std::array<Recipe, compute_block_count>;

double shape_cost(const std::array<double, roi_count>& field, int first, int regions) {
    const int tiles = tensor_tiles_per_warp / regions;
    const int group = 2 * (cuda_groups_per_warp / 2 / regions);
    double cost = 0;
    for (int r = 0; r < regions; ++r) {
        const int g = r + 1 == regions ? cuda_groups_per_warp - group * r : group;
        const int n = tiles * tensor_tile_cells + g * cuda_group_cells;
        cost += field[first + r] * n;
    }
    return cost;
}

Recipe choose(const std::array<double, roi_count>& field, int first, int count) {
    double costs[expected_warps + 1][bands + 1];
    char paths[expected_warps + 1][bands + 1]{};
    for (auto& row : costs) std::fill(std::begin(row), std::end(row), std::numeric_limits<double>::infinity());
    costs[0][0] = 0;
    for (int w = 0; w < expected_warps; ++w)
        for (int r = w; r < count; ++r)
            for (int type = 1; type <= 3 && r + type <= count; ++type) {
                const double cost = costs[w][r] + shape_cost(field, first + r, type);
                if (cost < costs[w + 1][r + type]) {
                    costs[w + 1][r + type] = cost;
                    paths[w + 1][r + type] = type;
                }
            }
    Recipe result{};
    for (int w = expected_warps; w > 0; --w) {
        const int type = paths[w][count];
        if (!type) throw std::logic_error("unreachable layout");
        result[w - 1] = type;
        count -= type;
    }
    return result;
}

void fill(Graph& graph, int b, Recipe recipe) {
    int roi = graph.block_roi_start[b];
    for (int w = 0; w < expected_warps; ++w)
        matched_detail::assign_warp(graph, b * expected_warps + w, recipe[w], roi);
    if (roi != graph.block_roi_start[b + 1]) throw std::logic_error("layout mismatch");
}

Recipes solve(Graph& graph, const Regional& regional, double lambda, unsigned seed) {
    std::array<double, roi_count> penalty{}, field{};
    const std::size_t neurons = compute_warp_count * (tensor_tiles_per_warp * tensor_tile_cells
                                   + cuda_groups_per_warp * cuda_group_cells);
    for (int r = 0; r < roi_count; ++r) {
        const auto& neighbors = graph.neighbors[r];
        const auto local = std::count_if(neighbors.begin(), neighbors.end(), [&](int i) {
            return graph.community[i] == graph.community[r];
        });
        penalty[r] = (static_cast<double>(local) - .29 * neighbors.size()) / 18.0;
        field[r] = double(regional.distances_sum[r]) / roi_count + lambda * penalty[r];
    }
    Recipes recipes{};
    for (int b = 0; b < compute_block_count; ++b) {
        recipes[b] = choose(field, graph.block_roi_start[b],
                           graph.block_roi_start[b + 1] - graph.block_roi_start[b]);
        fill(graph, b, recipes[b]);
    }
    for (int pass = 0; pass < 5; ++pass) {
        for (int j = 0; j < compute_block_count; ++j) {
            const int b = (j + pass * 11 + seed) % compute_block_count;
            const int first = graph.block_roi_start[b], end = graph.block_roi_start[b + 1];
            for (int r = first; r < end; ++r) {
                long long sum = 0;
                for (int s = 0; s < roi_count; ++s) {
                    const int d = r == s ? 2 : regional.distances[r * roi_count + s];
                    sum += graph.size[s] * (d + (d == 1));
                }
                field[r] = double(sum) / neurons + lambda * penalty[r];
            }
            recipes[b] = choose(field, first, end - first);
            fill(graph, b, recipes[b]);
        }
    }
    return recipes;
}
}

int main() {
    auto baseline = region_graph::build_matched();
    for (int b = 0; b < compute_block_count; ++b) {
        const int excess = baseline.block_roi_start[b + 1] - baseline.block_roi_start[b] - 2 * expected_warps;
        Recipe balanced{};
        for (int w = 0; w < expected_warps; ++w) balanced[w] = 2 + (w < excess) - (w < -excess);
        fill(baseline, b, balanced);
    }
    const Regional regional(baseline);
    std::puts("balanced shape");
    try {
        measure(baseline, regional, region_graph::matched_portal_lanes,
                region_graph::matched_tensor_fanin, region_graph::matched_cuda_inputs,
                region_graph::matched_local_portal_clique);
    } catch (const std::exception&) {}
    for (const auto lambda : {0.08, 0.04, 0.12, 0.0, 0.18, 0.24}) {
        auto attack = baseline;
        const auto recipes = solve(attack, regional, lambda, 0);
        for (int num = 6; num <= 24; ++num) for (int turn = 0; turn < 46; ++turn) {
            auto graph = baseline;
            for (int j = 0; j < num; ++j) {
                const int b = (7 * turn + 17 * j) % compute_block_count;
                fill(graph, b, recipes[b]);
            }
            std::printf("lambda=%.2f blocks=%d turn=%d\n", lambda, num, turn);
            try {
                measure(graph, regional, region_graph::matched_portal_lanes,
                        region_graph::matched_tensor_fanin, region_graph::matched_cuda_inputs,
                        region_graph::matched_local_portal_clique);
                std::puts("matched recipe");
                for (int b = 0; b < compute_block_count; ++b) {
                    for (int w = b * expected_warps; w < (b + 1) * expected_warps; ++w)
                        std::printf("%d", graph.warp_roi_start[w + 1] - graph.warp_roi_start[w]);
                    std::putchar('\n');
                }
                return 0;
            } catch (const std::exception&) {}
        }
    }
    return EXIT_FAILURE;
}
