#!/usr/bin/env bash
set -eu
root=$(cd "${1:-.}" && pwd)
overlay="$root/.vast-next/w46_aligned"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/plan.cpp" "$scratch/plan"; rmdir "$scratch"' EXIT
{
    cat <<'CPP'
#include "region_matched.hpp"
#include "region_launch.hpp"
#include <cstdio>
#include <numeric>
namespace relay_detail {
CPP
    sed -n '/constexpr unsigned lanes =/p; /constexpr unsigned empty_source =/p; /constexpr unsigned cached_rows =/p; /constexpr unsigned source_capacity =/p' "$overlay/region_relay_device.cuh"
    cat <<'CPP'
}
constexpr int warps = region_graph::compute_warp_count;
constexpr int blocks = region_launch::blocks;
constexpr int roi_count = region_graph::roi_count;
constexpr int portal_lanes = region_graph::matched_portal_lanes;
CPP
    sed -n '/constexpr int plan_stride =/p; /constexpr unsigned current_bits =/,/constexpr unsigned relay_plan_stride =/p' "$overlay/region_snn_device.cuh"
    echo 'constexpr size_t plan_words = compute_plan_words + size_t(relay_plan_stride) * blocks;'
    sed -n '/^extern "C" int region_build_plan/,/^}/p' "$overlay/region_snn.cu"
    cat <<'CPP'
int main() {
    const auto graph = region_graph::build_matched();
    std::vector<uint32_t> plan(plan_words);
    if (const int status = region_build_plan(plan.data(), plan.size())) {
        std::fprintf(stderr, "region_build_plan returned %d\n", status);
        return 1;
    }
    const auto placement = region_launch::build(graph);
    std::array<unsigned, region_launch::compute_warps + 1> warp_counts{};
    unsigned max_rois = 0, max_sources = 0;
    unsigned old_remote = 0, new_remote = 0, local_edges = 0;
    for (int b = 0; b < blocks; ++b) {
        const int active = placement.warp_start[b + 1] - placement.warp_start[b];
        if (active <= 0 || active > region_launch::compute_warps ||
            placement.warp_start[b] / region_launch::compute_warps !=
                (placement.warp_start[b + 1] - 1) / region_launch::compute_warps) return 9;
        ++warp_counts[active];
        const int first = placement.first_roi(graph, b);
        const int last = placement.first_roi(graph, b + 1);
        max_rois = std::max(max_rois, static_cast<unsigned>(last - first));
        std::array<bool, roi_count> remote_sources{};
        for (int w = placement.warp_start[b]; w < placement.warp_start[b+1]; ++w) {
            if (placement.block_for_warp[w] != b) return 2;
            const auto* const words = plan.data() + size_t(w) * plan_stride;
            const unsigned start = graph.warp_roi_start[w];
            const unsigned end = graph.warp_roi_start[w + 1];
            if (words[1] != start || words[2] != static_cast<unsigned>(first) ||
                (words[0] & 0xff) != end - start || words[3] > 2) return 3;
            for (unsigned roi = start; roi < end; ++roi) {
                std::vector<int> actual;
                bool publishes = false;
                for (unsigned lane = 0; lane < words[3] * 32; ++lane) {
                    const unsigned word = words[4 + lane];
                    const unsigned membership = word & route_multiplier_mask;
                    if ((membership & (1u << ((roi - start) * current_bits))) == 0) continue;
                    const bool remote = (word & remote_flag) != 0;
                    const unsigned slot = (word >> route_slot_shift) & route_slot_limit;
                    const unsigned source = remote ? slot : first + slot;
                    if (source >= roi_count ||
                        remote == (placement.block_of(graph, source) == b)) return 4;
                    actual.push_back(source);
                    if (remote) remote_sources[source] = true;
                    publishes |= remote;
                    old_remote += graph.block[source] != graph.block[roi];
                    new_remote += remote;
                    local_edges += !remote;
                }
                if (actual != graph.neighbors[roi] ||
                    publishes != ((words[0] & (1u << (8 + roi - start))) != 0)) return 5;
            }
        }
        const auto* const relay = plan.data() + compute_plan_words + size_t(b) * relay_plan_stride;
        unsigned sources = 0;
        for (int roi = 0; roi < roi_count; ++roi) {
            if (remote_sources[roi] && relay[region_launch::relay_plan_source_offset + sources++] != static_cast<unsigned>(roi)) return 6;
        }
        if (relay[0] != ((sources + 31u) & ~31u) || relay[1] != static_cast<unsigned>(placement.warp_start[b]) ||
            relay[2] != static_cast<unsigned>(placement.warp_start[b + 1])) return 7;
        max_sources = std::max(max_sources, sources);
    }
    const unsigned neurons = std::accumulate(graph.size.begin(), graph.size.end(), 0u);
    if (warp_counts[11] != 34 || neurons != 872960) return 8;
    std::printf("matched all directed edges; blocks=%d neurons=%u plan_words=%zu\n", blocks, neurons, plan_words);
    for (unsigned slots=1; slots<warp_counts.size(); ++slots)
        if (warp_counts[slots]) std::printf("ctas_warps%u=%u ",slots,warp_counts[slots]);
    std::putchar('\n');
    std::printf("local_edges=%u remote_edges=%u original_remote_edges=%u max_regions=%u max_relay_sources=%u\n",
                local_edges, new_remote, old_remote, max_rois, max_sources);
}
CPP
} | sed 's/\r$//' > "$scratch/plan.cpp"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHYBRID_REGION_COMPUTE_WARPS=11 \
    -DHYBRID_REGION_ALIGNED_MIN_SUBBLOCK_WARPS="${HYBRID_REGION_ALIGNED_MIN_SUBBLOCK_WARPS:-1}" \
    -I"$root" -I"$overlay" "$scratch/plan.cpp" -o "$scratch/plan"
"$scratch/plan"
