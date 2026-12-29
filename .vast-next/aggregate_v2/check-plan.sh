#!/usr/bin/env bash
set -eu
root=$(cd "${1:-.}" && pwd)
overlay="$root/.vast-next/aggregate"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/plan.cpp" "$scratch/plan"; rmdir "$scratch"' EXIT
{
    cat <<'CPP'
#include "region_matched.hpp"
#include <cstdio>
#include <cstdlib>
#include <numeric>
namespace relay_detail {
#define HYBRID_REGION_AGGREGATE_REMOTE 1
#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 1
CPP
    sed -n '/constexpr unsigned lanes = 32;/,/^__device__/{ /^__device__/d; p; }' "$overlay/region_relay_device.cuh"
    cat <<'CPP'
}
constexpr int warps = region_graph::compute_warp_count;
constexpr int blocks = region_graph::block_count;
constexpr int block_warps = region_graph::compute_warps_per_block;
constexpr int roi_count = region_graph::roi_count;
constexpr int portal_lanes = region_graph::matched_portal_lanes;
CPP
    sed -n '/constexpr int local_route_offset =/,+1p;
            /constexpr unsigned current_bits =/,/constexpr unsigned relay_inbox_words =/{ /constexpr unsigned relay_inbox_words =/d; p; }' "$overlay/region_snn_device.cuh"
    echo 'constexpr size_t plan_words = compute_plan_words + size_t(relay_plan_stride) * blocks;'
    sed -n '/^extern "C" int region_build_plan/,/^}/p' "$overlay/region_snn.cu"
    cat <<'CPP'
int main() {
    using namespace relay_detail;
    std::vector<uint32_t> plan(plan_words);
    if (const int status = region_build_plan(plan.data(), plan.size())) {
        std::fprintf(stderr, "region_build_plan returned %d\n", status);
        return 1;
    }
    const auto graph = region_graph::build_matched();
    unsigned max_remote = 0, max_local_row = 0, baseline_second_rows = 0;
    std::array<unsigned, packed_source_words + 1> degree_words{};
    for (int b = 0; b < blocks; ++b) {
        const auto* const relay = plan.data() + compute_plan_words + size_t(b) * relay_plan_stride;
        const auto* const aggregate = relay + 1 + source_capacity;
        const int first = graph.block_roi_start[b];
        const int last = graph.block_roi_start[b + 1];
        ++degree_words[aggregate[0]];
        for (int target = first; target < last; ++target) {
            std::vector<int> decoded;
            for (unsigned word = 0; word < aggregate[0]; ++word) {
                const unsigned packed = aggregate[aggregate_plan_head + word * lanes + (target - first)];
                for (unsigned i = 0; i < sources_per_word; ++i) {
                    const unsigned index = (packed >> (8 * i)) & 0xff;
                    if (index == empty_index) continue;
                    if (index >= relay[0]) return 2;
                    decoded.push_back(relay[1 + index]);
                }
            }
            std::vector<int> expected;
            for (int src : graph.neighbors[target])
                if (graph.block[src] != b) expected.push_back(src);
            if (decoded != expected) return 3;
            max_remote = std::max(max_remote, static_cast<unsigned>(decoded.size()));
        }
        for (int slot = 0; slot < block_warps; ++slot) {
            const int w = b * block_warps + slot;
            const auto* const route = plan.data() + size_t(w) * plan_stride;
            const unsigned desc = aggregate[1 + slot];
            const unsigned start = graph.warp_roi_start[w];
            const unsigned end = graph.warp_roi_start[w + 1];
            if ((desc & 31) != start - first || (desc >> 5) != end - start) return 4;
            if (route[3] == 2) ++baseline_second_rows;
            unsigned local_count = 0;
            for (unsigned i = 0; i < 32; ++i) if (route[local_route_offset + i]) ++local_count;
            max_local_row = std::max(max_local_row, local_count);
            for (unsigned target = start; target < end; ++target) {
                const unsigned flag = 1u << ((target - start) * region_current_bits);
                std::vector<int> local, expected;
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned entry = route[local_route_offset + i];
                    if (entry & flag) local.push_back(first + (entry >> route_slot_shift));
                }
                for (int src : graph.neighbors[target])
                    if (graph.block[src] == b) expected.push_back(src);
                if (local != expected) return 5;
            }
        }
    }
    std::printf("matched all local and remote edges; plan_words=%zu max_remote_degree=%u max_local_routes=%u baseline_second_row_warps=%u of %d\n",
                plan_words, max_remote, max_local_row, baseline_second_rows, warps);
    std::printf("packed fan-in words per CTA:");
    for (unsigned i = 0; i < degree_words.size(); ++i)
        if (degree_words[i]) std::printf(" %u:%u", i, degree_words[i]);
    std::putchar('\n');
}
CPP
} | sed 's/\r$//; s/constexpr unsigned current_bits = relay_detail::current_bits;/constexpr unsigned region_current_bits = relay_detail::current_bits;/; s/(1u << current_bits)/(1u << region_current_bits)/; s/2 \* current_bits + 1/2 * region_current_bits + 1/; s/(current_bits \* (roi - first))/(region_current_bits * (roi - first))/' > "$scratch/plan.cpp"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHYBRID_REGION_COMPUTE_WARPS=11 -I"$root" "$scratch/plan.cpp" -o "$scratch/plan"
"$scratch/plan"
