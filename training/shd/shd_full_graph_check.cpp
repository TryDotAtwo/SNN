#include "shd_full_graph.hpp"

#include <fstream>
#include <iostream>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        namespace f = shd::full;
        static_assert(f::neurons == 1059840 && f::slab_stride == 6144);
        static_assert(f::parameters == 3391488 && f::synaptic_weights == 2331648);
        const auto graph = f::make_graph();
        const auto stats = f::statistics(graph);
        const auto reference = region_graph::build_matched();
        std::vector<int> incoming(f::neurons), outgoing(f::neurons);
        std::vector<unsigned char> weights(f::parameters), biases(f::parameters), cell_bias(f::neurons);
        std::array<int, 4> shape{};

        const auto record_biases = [&](int first_cell, int first_bias, int count, int roi) {
            for (int i = 0; i < count; ++i) {
                require(graph.neuron_roi[first_cell + i] == roi, "neuron-to-ROI mapping");
                ++cell_bias[first_cell + i];
                ++biases[first_bias + i];
            }
        };
        for (int warp = 0; warp < f::warps; ++warp) {
            const int first = reference.warp_roi_start[warp];
            const int regions = reference.warp_roi_start[warp + 1] - first;
            const int tile_span = 12 / regions;
            ++shape[regions];
            for (int tile = 0; tile < 12; ++tile) {
                const auto& t = graph.tensors[warp * 12 + tile];
                const int next = (tile + 1) % tile_span == 0 ? tile + 1 - tile_span : tile + 1;
                require(t.first_cell == 1920 * warp + 128 * tile && t.source_cell == 1920 * warp + 128 * next,
                        "Tensor ring mapping");
                require(t.first_weight == 6144 * warp + 256 * tile &&
                        t.first_bias == 6144 * warp + 3072 + 128 * tile, "Tensor weight slots");
                record_biases(t.first_cell, t.first_bias, 128, first + tile / tile_span);
            }
            for (int p = 0; p < 6; ++p) {
                const auto& pair = graph.cuda_pairs[6 * warp + p];
                const int roi = p / (6 / regions);
                const int slot = 2 * tile_span * roi + p - (6 / regions) * roi;
                const int tile = slot / 2;
                const int next = (tile + 1) % tile_span == 0 ? tile + 1 - tile_span : tile + 1;
                require(pair.first_cell == 1920 * warp + 1536 + 64 * p &&
                        pair.input_cell[0] == 1920 * warp + 64 * slot &&
                        pair.input_cell[1] == 1920 * warp + 128 * next + 64 * (slot % 2), "CUDA pair inputs");
                require(pair.first_weight == 6144 * warp + 4608 + 128 * p &&
                        pair.first_bias == 6144 * warp + 5376 + 64 * p &&
                        pair.first_return == 6144 * warp + 5760 + 64 * p, "CUDA weight slots");
                const auto& t = graph.tensors[12 * warp + tile];
                require(t.return_cell[slot % 2] == pair.first_cell && t.return_weight[slot % 2] == pair.first_return,
                        "CUDA return mapping");
                record_biases(pair.first_cell, pair.first_bias, 64, first + roi);
            }
        }

        std::int64_t local_edges = 0;
        f::for_each_local_edge(graph, [&](int source, int target, int parameter) {
            require(source >= 0 && source < f::neurons && target >= 0 && target < f::neurons &&
                    parameter >= 0 && parameter < f::parameters, "edge exceeds native neuron or weight slab");
            require(source != target && graph.neuron_roi[source] == graph.neuron_roi[target], "local edge endpoints");
            ++weights[parameter];
            ++incoming[target];
            ++outgoing[source];
            ++local_edges;
        });
        require(local_edges == stats.tensor_edges + stats.cuda_edges, "local edge count");
        require(std::count(weights.begin(), weights.end(), 8) == 552 * 3072 &&
                std::count(weights.begin(), weights.end(), 1) == 552 * 1152, "weight sharing");
        require(std::count(cell_bias.begin(), cell_bias.end(), 1) == f::neurons, "neuron bias count");
        for (int p = 0; p < f::parameters; ++p) require((weights[p] != 0) + biases[p] == 1, "weight slab coverage");

        std::int64_t regional_edges = 0;
        for (int roi = 0; roi < f::regions_count; ++roi) {
            const auto& r = graph.regions[roi];
            const auto first = graph.roi_sources.begin() + graph.roi_offsets[roi];
            const auto end = graph.roi_sources.begin() + graph.roi_offsets[roi + 1];
            require(std::equal(first, end, reference.neighbors[roi].begin(), reference.neighbors[roi].end()),
                    "regional CSR differs from production");
            require(r.cells == reference.size[roi] && r.community == reference.community[roi], "ROI metadata");
            const int portal = r.warp * 1920 + 1536 + reference.cuda_first[roi] * 32;
            require(r.portal_cell == portal, "portal base mapping");
            int targets = 0;
            for (auto it = first; it != end; ++it) targets += reference.size[*it];
            for (int lane = 0; lane < 30; ++lane) {
                require(graph.neuron_roi[portal + lane] == roi, "portal source belongs to a different ROI");
                outgoing[portal + lane] += targets;
                regional_edges += targets;
            }
        }
        require(shape == std::array<int, 4>{0, 150, 358, 44} && graph.roi_sources.size() == 17802,
                "production ROI inventory changed");
        require(regional_edges == stats.regional_edges && regional_edges == 571123200, "regional edge count");
        for (int cell = 0; cell < f::neurons; ++cell) {
            const auto roi = graph.neuron_roi[cell];
            incoming[cell] += 30 * (graph.roi_offsets[roi + 1] - graph.roi_offsets[roi]);
        }
        const auto in_range = std::minmax_element(incoming.begin(), incoming.end());
        const auto out_range = std::minmax_element(outgoing.begin(), outgoing.end());

        std::cout << "warps with 1/2/3 ROI: " << shape[1] << '/' << shape[2] << '/' << shape[3] << '\n'
                  << "ROI arcs: " << graph.roi_sources.size() << "; degree " << stats.min_roi_degree
                  << ".." << stats.max_roi_degree << '\n'
                  << "Tensor/CUDA/regional edges: " << stats.tensor_edges << '/' << stats.cuda_edges
                  << '/' << regional_edges << "; total " << local_edges + regional_edges << '\n'
                  << "neuron in-degree " << *in_range.first << ".." << *in_range.second
                  << "; out-degree " << *out_range.first << ".." << *out_range.second << '\n';
        if (argc == 2) {
            std::ofstream out(argv[1], std::ios::binary);
            f::write_snapshot(graph, out);
            out.close();
            require(bool(out), "could not close snapshot");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
