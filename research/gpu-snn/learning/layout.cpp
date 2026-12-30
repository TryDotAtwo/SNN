// Export the production full-adaptive checkpoint and routing geometry.
// All checkpoint offsets are zero-based float32 indices, not byte offsets.
// Runs on the host. Link against the matching recall clock library.

#include "../recall/overlay.hpp"
#include "../../../training/shd/shd_full_graph.hpp"
#include "../../../training/shd/full_forward.cuh"
#include "../../../training/shd/full_inference.cuh"
#include "../../../training/shd/full_threshold.cuh"
#include "../../../training/shd/full_leak.cuh"
#include "../../../training/shd/full_transport.cuh"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace s = shd::full;
namespace f = full_shd;

static std::ofstream open_csv(const fs::path& dir, const char* name,
                              const char* header) {
    std::ofstream out(dir / name);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << header << '\n';
    return out;
}

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void export_layout(const fs::path& dir, int classes) {
    require(classes >= 2, "expected at least two output classes");

    // Use the actual production topology and production descriptor mapping.
    // No reconstruction of route packing, scheduler permutations or CSR order.
    const auto graph = s::make_graph();
    std::vector<std::uint32_t> plan(f::native_plan_words());
    const int status = f::native_plan(plan.data(), plan.size());
    if (status != 0)
        throw std::runtime_error("native_plan status " + std::to_string(status));

    const auto map = f::transport_map(graph, plan);
    require(map.regions.size() == s::regions_count, "region count mismatch");
    require(map.edges.size() == graph.roi_sources.size(), "edge count mismatch");

    // FullModel's full-adaptive layout in shd_full_cuda.cu. Its private
    // constants ticks, bands, quant_families are not exported by the headers.
    constexpr int ticks = 100;
    constexpr int bands = 140;
    constexpr int quant_families = 3;
    constexpr int bin_ticks = f::inference_bin_ticks;
    static_assert(ticks % bin_ticks == 0);
    constexpr int width = ticks / bin_ticks * s::regions_count;

    using Offset = std::int64_t;
    constexpr Offset readout = s::parameters;
    const Offset bias = readout + Offset(width) * classes;
    const Offset theta = bias + classes;
    const Offset leak = theta + f::threshold_count(f::ThresholdMode::PerModule);
    const Offset reset = leak + f::leak_count(f::LeakMode::PerModule);
    const Offset strength = reset + s::regions_count;
    const Offset decay = strength + s::regions_count;
    const Offset incoming_gain = decay + s::regions_count;
    const Offset input_gain = incoming_gain + s::regions_count;
    const Offset steps = input_gain + bands;
    const Offset edges = steps + Offset(s::warps) * quant_families;
    const Offset parameters = edges + Offset(map.edges.size());

    fs::create_directories(dir);

    auto meta = open_csv(dir, "meta.csv", "key,value");
    auto put = [&](const char* key, Offset value) {
        meta << key << ',' << value << '\n';
    };

    put("blocks", s::blocks);
    put("warps_per_block", s::warps_per_block);
    put("warps", s::warps);
    put("regions", s::regions_count);
    put("neurons", s::neurons);
    put("lanes", s::lanes);
    put("portal_lanes", s::portal_lanes);
    put("tiles_per_warp", s::tiles_per_warp);
    put("pairs_per_warp", s::pairs_per_warp);
    put("tile_cells", s::tile_cells);
    put("pair_cells", s::pair_cells);
    put("cells_per_warp", s::cells_per_warp);
    put("slab_stride", s::slab_stride);
    put("modules_per_warp", f::thresholds_per_warp);
    put("classes", classes);
    put("ticks", ticks);
    put("bin_ticks", bin_ticks);
    put("width", width);
    put("bands", bands);
    put("readout", readout);
    put("bias", bias);
    put("bias0", bias);
    put("bias1", bias + 1);
    put("theta", theta);
    put("leak", leak);
    put("reset", reset);
    put("strength", strength);
    put("decay", decay);
    put("incoming_gain", incoming_gain);
    put("input_gain", input_gain);
    put("steps", steps);
    put("edges", edges);
    put("edge_count", Offset(map.edges.size()));
    put("parameters", parameters);

    auto slabs = open_csv(dir, "slabs.csv", "kind,offset,size");
    auto slab = [&](const char* kind, int begin, int end) {
        require(begin >= 0 && end >= begin && end <= s::slab_stride,
                "invalid slab extent");
        slabs << kind << ',' << begin << ',' << end - begin << '\n';
    };

    // These five offsets are relative to warp * slab_stride.
    slab("tensor_weight", 0, s::tensor_bias_offset);
    slab("tensor_bias", s::tensor_bias_offset, s::cuda_weight_offset);
    slab("cuda_weight", s::cuda_weight_offset, s::cuda_bias_offset);
    slab("cuda_bias", s::cuda_bias_offset, s::cuda_return_offset);
    slab("cuda_return", s::cuda_return_offset, s::slab_stride);

    auto regions = open_csv(
        dir, "regions.csv",
        "roi,block,warp,community,first_tile,tiles,first_pair,pairs,"
        "cells,portal_cell,begin,end");

    auto tiles = open_csv(
        dir, "tiles.csv",
        "roi,warp,slot,first_cell,source_cell,first_weight,first_bias,"
        "return_cell0,return_cell1,return_weight0,return_weight1,"
        "module,theta,leak");

    auto pairs = open_csv(
        dir, "pairs.csv",
        "roi,warp,slot,first_cell,input_cell0,input_cell1,first_weight,"
        "first_bias,first_return,module0,module1,theta0,theta1,leak0,leak1");

    auto portals = open_csv(dir, "portals.csv", "roi,lane,cell");

    auto routes = open_csv(
        dir, "edges.csv",
        "index,dst,src,slot,word,shift,writable,weight");

    for (int roi = 0; roi < s::regions_count; ++roi) {
        const auto& r = graph.regions[roi];
        const auto& transport = map.regions[roi];
        const int warp = r.warp;
        const int block = warp / s::warps_per_block;
        const int first_tile = r.first_tile - warp * s::tiles_per_warp;
        const int first_pair = r.first_pair - warp * s::pairs_per_warp;

        require(first_tile >= 0 &&
                    first_tile + r.tiles <= s::tiles_per_warp,
                "invalid warp-relative tensor slots");
        require(first_pair >= 0 &&
                    first_pair + r.pairs <= s::pairs_per_warp,
                "invalid warp-relative CUDA slots");
        require(transport.begin == graph.roi_offsets[roi] &&
                    transport.end == graph.roi_offsets[roi + 1],
                "transport checkpoint order mismatch");
        require(r.cells == r.tiles * s::tile_cells + r.pairs * s::pair_cells,
                "region cell count mismatch");

        regions << roi << ',' << block << ',' << warp << ','
                << r.community << ',' << first_tile << ',' << r.tiles << ','
                << first_pair << ',' << r.pairs << ',' << r.cells << ','
                << r.portal_cell << ',' << transport.begin << ','
                << transport.end << '\n';

        for (int j = 0; j < r.tiles; ++j) {
            const auto& tile = graph.tensors[r.first_tile + j];
            const int slot = first_tile + j;
            const int module = f::threshold_module(tile.first_cell);

            require(graph.neuron_roi.at(tile.first_cell) == roi,
                    "tensor ownership mismatch");

            tiles << roi << ',' << warp << ',' << slot << ','
                  << tile.first_cell << ',' << tile.source_cell << ','
                  << tile.first_weight << ',' << tile.first_bias << ','
                  << tile.return_cell[0] << ',' << tile.return_cell[1] << ','
                  << tile.return_weight[0] << ',' << tile.return_weight[1]
                  << ',' << module << ',' << theta + module << ','
                  << leak + module << '\n';
        }

        for (int j = 0; j < r.pairs; ++j) {
            const auto& pair = graph.cuda_pairs[r.first_pair + j];
            const int slot = first_pair + j;
            const int m0 = f::threshold_module(pair.first_cell);
            const int m1 = f::threshold_module(pair.first_cell + s::lanes);

            require(graph.neuron_roi.at(pair.first_cell) == roi &&
                        graph.neuron_roi.at(pair.first_cell + s::lanes) == roi,
                    "CUDA pair ownership mismatch");

            pairs << roi << ',' << warp << ',' << slot << ','
                  << pair.first_cell << ',' << pair.input_cell[0] << ','
                  << pair.input_cell[1] << ',' << pair.first_weight << ','
                  << pair.first_bias << ',' << pair.first_return << ','
                  << m0 << ',' << m1 << ',' << theta + m0 << ','
                  << theta + m1 << ',' << leak + m0 << ',' << leak + m1
                  << '\n';
        }

        // The publication mask comes from the low half of the first
        // CUDA pair. Logical neuron indices come directly from Region.
        for (int lane = 0; lane < s::portal_lanes; ++lane) {
            const int cell = r.portal_cell + lane;
            require(graph.neuron_roi.at(cell) == roi,
                    "portal ownership mismatch");
            portals << roi << ',' << lane << ',' << cell << '\n';
        }

        for (int k = transport.begin; k < transport.end; ++k) {
            const auto& e = map.edges.at(k);
            require(e.source == graph.roi_sources.at(k),
                    "transport source mismatch");
            require(e.shift == 0 || e.shift == 10 || e.shift == 20,
                    "unexpected native route field");
            // full_transport.cu leaves the third one-bit target fixed.
            // Its checkpoint position still exists.
            const int writable = int(e.shift != 20);
            routes << k << ',' << roi << ',' << e.source << ','
                   << e.slot << ',' << e.word << ',' << e.shift << ','
                   << writable << ',' << edges + k << '\n';
        }
    }

    meta.close();
    slabs.close();
    regions.close();
    tiles.close();
    pairs.close();
    portals.close();
    routes.close();
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3)
            throw std::invalid_argument("usage: layout OUT_DIR [classes=2]");
        const int classes = argc == 3 ? std::stoi(argv[2]) : 2;
        export_layout(argv[1], classes);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "layout: " << e.what() << '\n';
        return 1;
    }
}
